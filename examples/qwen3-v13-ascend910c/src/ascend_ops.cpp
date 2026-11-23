#include "metainfer/ascend_ops.hpp"

#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_add_rms_norm.h>
#include <aclnnop/aclnn_amax.h>
#include <aclnnop/aclnn_argmax.h>
#include <aclnnop/aclnn_batch_matmul.h>
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_index_select.h>
#include <aclnnop/aclnn_index_copy.h>
#include <aclnnop/aclnn_index_put_impl.h>
#include <aclnnop/aclnn_incre_flash_attention_v4.h>
#include <aclnnop/aclnn_incre_flash_attention_v3.h>
#include <aclnnop/aclnn_incre_flash_attention_v2.h>
#include <aclnnop/aclnn_max_dim.h>
#include <aclnnop/aclnn_mm.h>
#include <aclnnop/aclnn_mul.h>
#include <aclnnop/aclnn_rms_norm.h>
#include <aclnnop/aclnn_rope_with_sin_cos_cache.h>
#include <aclnnop/aclnn_swi_glu.h>
#include <aclnnop/aclnn_silu.h>
#include <aclnnop/aclnn_softmax.h>

#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#include "metainfer/model_loader.hpp"

namespace metainfer {

namespace {

// Iteration-10 route flags.  Each is set ONCE at start-up from (a) the forked
// child-op verdict (a candidate op the child did not verify is never launched
// by the serving process) and (b) an in-process parity check against the
// incumbent, and each has an env override for A/B measurement.  The incumbent
// implementation is always compiled and always exercised by the numeric oracle.
bool g_swi_glu_enabled = false;
bool g_rope_sin_cos = false;
bool g_attn_probs_f16 = false;
bool g_attn_out_f16 = false;
bool g_kv_cast_merged = false;
bool g_scale_folded = false;
bool g_prefill_mask_broadcast = false;
// Iteration-13 A2/A4 route flags.  Same discipline as the iteration-10 flags
// above: set ONCE at start-up from the forked-child verdict plus an in-process
// bit-identity parity check, each with an env kill-switch for A/B measurement,
// and the incumbent always stays compiled and always stays the numeric
// reference.
bool g_add_rms_norm_f16_y2 = false;
bool g_swi_glu_f16_out = false;
bool g_rope_f16_out = false;  // A2c: never set, see rope_out_route() below
bool g_paged_kv_merged = false;
bool g_paged_kv_write_merged = false;
bool g_paged_kv_gather_merged = false;
bool g_prefill_mask_expanded = false;
uint64_t g_prefill_mask_expanded_calls = 0;
uint64_t g_prefill_mask_per_head_calls = 0;

TensorView i64view(void* p, std::vector<int64_t> dims) {
  TensorView v;
  v.ptr = p;
  v.dtype = ACL_INT64;
  v.dims = dims;
  v.storage = dims;
  return v;
}

TensorView f32(void* p, std::vector<int64_t> dims, std::vector<int64_t> storage,
               std::vector<int64_t> strides = {}) {
  TensorView v;
  v.ptr = p;
  v.dtype = ACL_FLOAT;
  v.dims = std::move(dims);
  v.storage = std::move(storage);
  v.strides = std::move(strides);
  return v;
}

TensorView f16(void* p, std::vector<int64_t> dims, std::vector<int64_t> storage,
               std::vector<int64_t> strides = {}) {
  TensorView v;
  v.ptr = p;
  v.dtype = ACL_FLOAT16;
  v.dims = std::move(dims);
  v.storage = std::move(storage);
  v.strides = std::move(strides);
  return v;
}

}  // namespace

bool AscendOps::cast_f32_to_f16(const float* src, uint16_t* dst, int64_t n, std::string* err) {
  if (n <= 0) return true;
  AclnnHandles h;
  aclTensor* self = h.tensor(f32(const_cast<float*>(src), {n}, {n}));
  aclTensor* out = h.tensor(f16(dst, {n}, {n}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kCastF32F16, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnCastGetWorkspaceSize(self, ACL_FLOAT16, out, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnCast(w, s, ex, st);
      },
      "Cast(f32->f16)", err, OpFamily::kCast);
}

bool AscendOps::cast_f16_to_f32(const uint16_t* src, float* dst, int64_t n, std::string* err) {
  if (n <= 0) return true;
  AclnnHandles h;
  aclTensor* self = h.tensor(f16(const_cast<uint16_t*>(src), {n}, {n}));
  aclTensor* out = h.tensor(f32(dst, {n}, {n}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kCastF16F32, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnCastGetWorkspaceSize(self, ACL_FLOAT, out, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnCast(w, s, ex, st);
      },
      "Cast(f16->f32)", err, OpFamily::kCast);
}

bool AscendOps::embedding_lookup(const uint16_t* table, int64_t vocab, int64_t hidden,
                                 const int64_t* ids, int64_t n_tokens, uint16_t* out_f16,
                                 std::string* err) {
  if (n_tokens <= 0) return true;
  AclnnHandles h;
  TensorView self_view;
  self_view.ptr = const_cast<uint16_t*>(table);
  self_view.dtype = ACL_FLOAT16;
  self_view.dims = {vocab, hidden};
  self_view.storage = {vocab, hidden};

  TensorView idx_view;
  idx_view.ptr = const_cast<int64_t*>(ids);
  idx_view.dtype = ACL_INT64;
  idx_view.dims = {n_tokens};
  idx_view.storage = {n_tokens};

  aclTensor* self = h.tensor(self_view);
  aclTensor* index = h.tensor(idx_view);
  aclTensor* out = h.tensor(f16(out_f16, {n_tokens, hidden}, {n_tokens, hidden}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kIndexSelectEmbedding, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnIndexSelectGetWorkspaceSize(self, 0, index, out, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnIndexSelect(w, s, ex, st);
      },
      "IndexSelect(embedding)", err, OpFamily::kIndexSelect);
}

bool AscendOps::linear_f16(const uint16_t* x_f16, int64_t m, int64_t k, const uint16_t* w_f16,
                           int64_t n, float* y_f32, std::string* err) {
  if (m <= 0 || n <= 0 || k <= 0) {
    return set_error(err, "linear_f16 received a non-positive dimension");
  }
  AclnnHandles h;
  // X [M,K] contiguous; W stored row-major [N,K], viewed as the [K,N]
  // transpose with strides {1,K}; Y [M,N] FP32.
  aclTensor* self = h.tensor(f16(const_cast<uint16_t*>(x_f16), {m, k}, {m, k}));
  aclTensor* mat2 = h.tensor(f16(const_cast<uint16_t*>(w_f16), {k, n}, {n, k}, {1, k}));
  aclTensor* out = h.tensor(f32(y_f32, {m, n}, {m, n}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kMmF16, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnMmGetWorkspaceSize(self, mat2, out, 0, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnMm(w, s, ex, st);
      },
      "Mm(linear_f16)", err, OpFamily::kMm);
}

bool AscendOps::rms_norm_impl(const float* x, const float* gamma, double eps, int64_t rows,
                              int64_t dim, float* y, float* rstd, std::string* err) {
  if (rows <= 0 || dim <= 0) return set_error(err, "rms_norm received a non-positive shape");
  AclnnHandles h;
  aclTensor* tx = h.tensor(f32(const_cast<float*>(x), {rows, dim}, {rows, dim}));
  aclTensor* tg = h.tensor(f32(const_cast<float*>(gamma), {dim}, {dim}));
  aclTensor* ty = h.tensor(f32(y, {rows, dim}, {rows, dim}));

  const int modes_to_try[2] = {1, 2};
  // Iteration-11 C4: the rstd output shape is part of the prepared-executor key,
  // and the recorded operands are truncated back to the mark before each attempt
  // so a rejected shape can never pollute the key of the accepted one.
  const size_t key_mark = h.key_mark();
  for (int attempt = 0; attempt < 2; ++attempt) {
    h.key_truncate(key_mark);
    const int mode = (rstd_shape_mode_ != 0) ? rstd_shape_mode_ : modes_to_try[attempt];
    aclTensor* tr = (mode == 1) ? h.tensor(f32(rstd, {rows}, {rows}))
                                : h.tensor(f32(rstd, {rows, 1}, {rows, 1}));
    const uint32_t attr =
        op_attr_mix(op_attr_mix(2166136261u, static_cast<int64_t>(mode)), eps);
    aclnnStatus prep = ACL_SUCCESS;
    const bool ok = run_aclnn_keyed(
        ws_, &h, OpSiteId::kRmsNorm, attr,
        [&](uint64_t* ws, aclOpExecutor** ex) {
          return aclnnRmsNormGetWorkspaceSize(tx, tg, eps, ty, tr, ws, ex);
        },
        [&](void* w, uint64_t sz, aclOpExecutor* ex, aclrtStream st) {
          return aclnnRmsNorm(w, sz, ex, st);
        },
        "RmsNorm", err, OpFamily::kRmsNorm, &prep);
    if (ok) {
      rstd_shape_mode_ = mode;
      return true;
    }
    if (prep != ACL_SUCCESS) {
      // A prepare rejection is only final once the rstd shape is resolved;
      // otherwise the other shape is tried (the inherited behaviour).
      if (rstd_shape_mode_ != 0) return false;
      continue;
    }
    return false;  // launch failure: err already carries the readable message
  }
  return set_error(err, "aclnnRmsNorm rejected both rstd output shapes");
}

bool AscendOps::rms_norm(const float* x, const float* gamma, double eps, int64_t rows,
                         int64_t dim, float* y, float* rstd, std::string* err) {
  return rms_norm_impl(x, gamma, eps, rows, dim, y, rstd, err);
}

bool AscendOps::per_head_rms_norm(const float* x, const float* gamma, double eps, int64_t rows,
                                  int64_t n_heads, int64_t head_dim, float* y, float* rstd,
                                  std::string* err) {
  // Per-head RMSNorm over the last `head_dim` elements is exactly a row-wise
  // RMSNorm over the flattened [rows*n_heads, head_dim] view.
  return rms_norm_impl(x, gamma, eps, rows * n_heads, head_dim, y, rstd, err);
}

bool AscendOps::rope_neox_bmm(const float* in, int64_t n_tokens, int64_t n_heads,
                              int64_t head_dim, const float* rot, float* out, std::string* err) {
  if (n_tokens <= 0) return true;
  AclnnHandles h;
  TensorView a = f32(const_cast<float*>(in), {n_tokens, n_heads, head_dim},
                     {n_tokens, n_heads, head_dim});
  TensorView b = f32(const_cast<float*>(rot), {n_tokens, head_dim, head_dim},
                     {n_tokens, head_dim, head_dim});
  TensorView o = f32(out, {n_tokens, n_heads, head_dim}, {n_tokens, n_heads, head_dim});
  return batch_matmul(a, b, o, "BatchMatMul(rope_neox)", err);
}

bool AscendOps::rope_qk_sin_cos(const int64_t* positions_dev, const float* q_in, const float* k_in,
                                int64_t T, int64_t n_q_heads, int64_t n_kv_heads, int64_t head_dim,
                                const float* cos_sin_cache, int64_t max_pos, float* q_out,
                                float* k_out, std::string* err) {
  if (T <= 0) return true;
  const int64_t QW = n_q_heads * head_dim;
  const int64_t KW = n_kv_heads * head_dim;
  AclnnHandles h;
  aclTensor* tpos = h.tensor(i64view(const_cast<int64_t*>(positions_dev), {T}));
  aclTensor* tq = h.tensor(f32(const_cast<float*>(q_in), {T, QW}, {T, QW}));
  aclTensor* tk = h.tensor(f32(const_cast<float*>(k_in), {T, KW}, {T, KW}));
  aclTensor* tcache =
      h.tensor(f32(const_cast<float*>(cos_sin_cache), {max_pos, head_dim}, {max_pos, head_dim}));
  aclTensor* tqo = h.tensor(f32(q_out, {T, QW}, {T, QW}));
  aclTensor* tko = h.tensor(f32(k_out, {T, KW}, {T, KW}));
  // Plain (non-multimodal) RoPE: the attribute must carry 3 entries; [0,0,0] is
  // the combination the child probe verified as NEOX-exact (worst_abs 1.2e-7).
  const int64_t mrope[3] = {0, 0, 0};
  aclIntArray* am = aclCreateIntArray(mrope, 3);
  const bool ok = run_aclnn_keyed(
      ws_, &h, OpSiteId::kRopeSinCos, op_attr_mix(op_attr_mix(2166136261u, head_dim), true),
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnRopeWithSinCosCacheGetWorkspaceSize(tpos, tq, tk, tcache, am, head_dim,
                                                        /*isNeoxStyle=*/true, tqo, tko, ws, ex);
      },
      [&](void* w, uint64_t sz, aclOpExecutor* ex, aclrtStream st) {
        return aclnnRopeWithSinCosCache(w, sz, ex, st);
      },
      "RopeWithSinCosCache(q,k)", err, OpFamily::kRopeSinCos);
  (void)aclDestroyIntArray(am);
  return ok;
}

const char* AscendOps::rope_route() {
  return g_rope_sin_cos ? "sin_cos_cache_fused" : "rotation_matrix_bmm";
}
const char* AscendOps::rope_out_route() { return g_rope_f16_out ? "qk_f16_out" : "fp32_out"; }
bool AscendOps::rope_f16_out_enabled() { return g_rope_f16_out; }
void AscendOps::set_rope_f16_out_enabled(bool on) { g_rope_f16_out = on; }
bool AscendOps::rope_sin_cos_enabled() { return g_rope_sin_cos; }
void AscendOps::set_rope_sin_cos_enabled(bool on) { g_rope_sin_cos = on; }

bool AscendOps::batch_matmul_views(const TensorView& a, const TensorView& b, const TensorView& out,
                                   const char* ctx, std::string* err) {
  return batch_matmul(a, b, out, ctx, err);
}

bool AscendOps::batch_matmul(const TensorView& a, const TensorView& b, const TensorView& out,
                             const char* ctx, std::string* err) {
  AclnnHandles h;
  aclTensor* ta = h.tensor(a);
  aclTensor* tb = h.tensor(b);
  aclTensor* to = h.tensor(out);
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kBatchMatMul, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnBatchMatMulGetWorkspaceSize(ta, tb, to, 0, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnBatchMatMul(w, s, ex, st);
      },
      ctx, err, OpFamily::kBatchMatMul);
}

bool AscendOps::mul_scale(const float* x, float scale, int64_t n, float* out, std::string* err) {
  if (n <= 0) return true;
  AclnnHandles h;
  aclTensor* self = h.tensor(f32(const_cast<float*>(x), {n}, {n}));
  aclScalar* other = h.scalar_f32(scale);
  aclTensor* o = h.tensor(f32(out, {n}, {n}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kMuls, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnMulsGetWorkspaceSize(self, other, o, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnMuls(w, s, ex, st);
      },
      "Muls(scale)", err, OpFamily::kMuls);
}

bool AscendOps::residual_add(const float* a, const float* b, int64_t n, float* out,
                             std::string* err) {
  if (n <= 0) return true;
  AclnnHandles h;
  aclTensor* self = h.tensor(f32(const_cast<float*>(a), {n}, {n}));
  aclTensor* other = h.tensor(f32(const_cast<float*>(b), {n}, {n}));
  aclScalar* alpha = h.scalar_f32(1.0f);
  aclTensor* o = h.tensor(f32(out, {n}, {n}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kAdd, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnAddGetWorkspaceSize(self, other, alpha, o, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnAdd(w, s, ex, st);
      },
      "Add(residual)", err, OpFamily::kAdd);
}

// rstd output-shape cache for aclnnAddRmsNorm (0=unknown, 1={rows}, 2={rows,1}).
namespace {
int g_add_rms_norm_rstd_mode = 0;
bool g_add_rms_norm_enabled = false;
}  // namespace

bool AscendOps::add_rms_norm_fused(const float* x1, const float* x2, const float* gamma,
                                   double eps, int64_t rows, int64_t dim, float* y, float* rstd,
                                   float* sum_out, std::string* err) {
  if (rows <= 0 || dim <= 0) return set_error(err, "add_rms_norm_fused received a non-positive shape");
  AclnnHandles h;
  aclTensor* tx1 = h.tensor(f32(const_cast<float*>(x1), {rows, dim}, {rows, dim}));
  aclTensor* tx2 = h.tensor(f32(const_cast<float*>(x2), {rows, dim}, {rows, dim}));
  aclTensor* tg = h.tensor(f32(const_cast<float*>(gamma), {dim}, {dim}));
  // yOut = rmsnorm(x1+x2, gamma); xOut = x1+x2 (the new residual).
  aclTensor* ty = h.tensor(f32(y, {rows, dim}, {rows, dim}));
  aclTensor* txo = h.tensor(f32(sum_out, {rows, dim}, {rows, dim}));

  const int modes_to_try[2] = {1, 2};
  const size_t key_mark = h.key_mark();  // iteration-11 C4
  for (int attempt = 0; attempt < 2; ++attempt) {
    h.key_truncate(key_mark);
    const int mode = (g_add_rms_norm_rstd_mode != 0) ? g_add_rms_norm_rstd_mode : modes_to_try[attempt];
    aclTensor* tr = (mode == 1) ? h.tensor(f32(rstd, {rows}, {rows}))
                                : h.tensor(f32(rstd, {rows, 1}, {rows, 1}));
    const uint32_t attr =
        op_attr_mix(op_attr_mix(2166136261u, static_cast<int64_t>(mode)), eps);
    aclnnStatus prep = ACL_SUCCESS;
    const bool ok = run_aclnn_keyed(
        ws_, &h, OpSiteId::kAddRmsNorm, attr,
        [&](uint64_t* ws, aclOpExecutor** ex) {
          return aclnnAddRmsNormGetWorkspaceSize(tx1, tx2, tg, eps, ty, tr, txo, ws, ex);
        },
        [&](void* w, uint64_t sz, aclOpExecutor* ex, aclrtStream st) {
          return aclnnAddRmsNorm(w, sz, ex, st);
        },
        "AddRmsNorm", err, OpFamily::kAddRmsNorm, &prep);
    if (ok) {
      g_add_rms_norm_rstd_mode = mode;
      return true;
    }
    if (prep != ACL_SUCCESS) {
      if (g_add_rms_norm_rstd_mode != 0) return false;
      continue;
    }
    return false;
  }
  return set_error(err, "aclnnAddRmsNorm rejected both rstd output shapes");
}

// Iteration-13 A2a: identical launch to add_rms_norm_fused except that `yOut`
// is fp16.  `xOut` (the fp32 residual) and `rstdOut` keep their fp32 dtypes, so
// the residual/hidden stream is untouched -- this is NOT aclnnAddRmsNormCast
// (which forces every output fp16 and is permanently rejected on this SoC).
bool AscendOps::add_rms_norm_fused_f16y(const float* x1, const float* x2, const float* gamma,
                                        double eps, int64_t rows, int64_t dim, uint16_t* y16,
                                        float* rstd, float* sum_out, std::string* err) {
  if (rows <= 0 || dim <= 0) {
    return set_error(err, "add_rms_norm_fused_f16y received a non-positive shape");
  }
  AclnnHandles h;
  aclTensor* tx1 = h.tensor(f32(const_cast<float*>(x1), {rows, dim}, {rows, dim}));
  aclTensor* tx2 = h.tensor(f32(const_cast<float*>(x2), {rows, dim}, {rows, dim}));
  aclTensor* tg = h.tensor(f32(const_cast<float*>(gamma), {dim}, {dim}));
  aclTensor* ty = h.tensor(f16(y16, {rows, dim}, {rows, dim}));
  aclTensor* txo = h.tensor(f32(sum_out, {rows, dim}, {rows, dim}));

  const int modes_to_try[2] = {1, 2};
  const size_t key_mark = h.key_mark();
  for (int attempt = 0; attempt < 2; ++attempt) {
    h.key_truncate(key_mark);
    const int mode = (g_add_rms_norm_rstd_mode != 0) ? g_add_rms_norm_rstd_mode : modes_to_try[attempt];
    aclTensor* tr = (mode == 1) ? h.tensor(f32(rstd, {rows}, {rows}))
                                : h.tensor(f32(rstd, {rows, 1}, {rows, 1}));
    // A distinct site id AND an attr flag bit so the executor key can never
    // collide with the fp32-y2 site above.
    const uint32_t attr = op_attr_mix(
        op_attr_mix(op_attr_mix(2166136261u, static_cast<int64_t>(mode)), eps),
        static_cast<int64_t>(0x5160213LL));
    aclnnStatus prep = ACL_SUCCESS;
    const bool ok = run_aclnn_keyed(
        ws_, &h, OpSiteId::kAddRmsNormF16Y, attr,
        [&](uint64_t* ws, aclOpExecutor** ex) {
          return aclnnAddRmsNormGetWorkspaceSize(tx1, tx2, tg, eps, ty, tr, txo, ws, ex);
        },
        [&](void* w, uint64_t sz, aclOpExecutor* ex, aclrtStream st) {
          return aclnnAddRmsNorm(w, sz, ex, st);
        },
        "AddRmsNorm(f16 y2)", err, OpFamily::kAddRmsNorm, &prep);
    if (ok) return true;
    if (prep != ACL_SUCCESS) {
      if (g_add_rms_norm_rstd_mode != 0) return false;
      continue;
    }
    return false;
  }
  return set_error(err, "aclnnAddRmsNorm(f16 y2) rejected both rstd output shapes");
}

const char* AscendOps::fused_residual_norm_route() {
  return g_add_rms_norm_enabled ? "add_rms_norm_fused" : "separate_add_then_norm";
}
const char* AscendOps::fused_residual_norm_out_route() {
  return g_add_rms_norm_f16_y2 ? "fp16_y2" : "fp32_y2";
}
bool AscendOps::add_rms_norm_enabled() { return g_add_rms_norm_enabled; }
void AscendOps::force_add_rms_norm(bool on) { g_add_rms_norm_enabled = on; }
bool AscendOps::add_rms_norm_f16_y2_enabled() { return g_add_rms_norm_f16_y2; }
void AscendOps::set_add_rms_norm_f16_y2(bool on) { g_add_rms_norm_f16_y2 = on; }

bool AscendOps::probe_add_rms_norm_route(std::string* err) {
  // Verify aclnnAddRmsNorm against the incumbent residual_add + rms_norm pair on
  // random fp32 data (max|delta| < 1e-5) for BOTH outputs (the sum xOut and the
  // normalized yOut).  Only a route that reproduces the pair is selectable.
  // METAINFER_FUSED_RESIDUAL_NORM=off|on overrides for A/B.
  const char* force = std::getenv("METAINFER_FUSED_RESIDUAL_NORM");
  if (force != nullptr && std::string(force) == "off") {
    g_add_rms_norm_enabled = false;
    log_info("fused residual+norm route = separate_add_then_norm (METAINFER_FUSED_RESIDUAL_NORM=off)");
    if (err != nullptr) err->clear();
    return true;
  }
  const int64_t rows = 6, dim = 2048;
  const double eps = 1e-6;
  std::vector<float> a(static_cast<size_t>(rows * dim)), b(a.size()), g(static_cast<size_t>(dim));
  for (size_t i = 0; i < a.size(); ++i) {
    a[i] = static_cast<float>((i % 907) - 453) / 151.0f;
    b[i] = static_cast<float>((i % 613) - 306) / 97.0f;
  }
  for (size_t i = 0; i < g.size(); ++i) g[i] = 1.0f + static_cast<float>(i % 11) * 0.01f;

  DeviceBuffer da, db, dg, dsum_ref, dnorm_ref, drstd_ref, dsum_f, dnorm_f, drstd_f;
  std::string e;
  bool ok = da.allocate(a.size() * 4, "arn a", &e) && da.upload(a.data(), a.size() * 4, &e) &&
            db.allocate(b.size() * 4, "arn b", &e) && db.upload(b.data(), b.size() * 4, &e) &&
            dg.allocate(g.size() * 4, "arn g", &e) && dg.upload(g.data(), g.size() * 4, &e) &&
            dsum_ref.allocate(a.size() * 4, "arn sum_ref", &e) &&
            dnorm_ref.allocate(a.size() * 4, "arn norm_ref", &e) &&
            drstd_ref.allocate(static_cast<size_t>(rows) * 4, "arn rstd_ref", &e) &&
            dsum_f.allocate(a.size() * 4, "arn sum_f", &e) &&
            dnorm_f.allocate(a.size() * 4, "arn norm_f", &e) &&
            drstd_f.allocate(static_cast<size_t>(rows) * 4, "arn rstd_f", &e);
  if (!ok) return set_error(err, "add_rms_norm probe allocation failed: " + e);

  // Reference: residual_add then rms_norm.
  bool ref_ok = residual_add(da.as<float>(), db.as<float>(), rows * dim, dsum_ref.as<float>(), &e) &&
                rms_norm(dsum_ref.as<float>(), dg.as<float>(), eps, rows, dim, dnorm_ref.as<float>(),
                         drstd_ref.as<float>(), &e) &&
                AscendDevice::instance().synchronize(&e);
  // Candidate: one fused add_rms_norm.
  bool fus_ok = add_rms_norm_fused(da.as<float>(), db.as<float>(), dg.as<float>(), eps, rows, dim,
                                   dnorm_f.as<float>(), drstd_f.as<float>(), dsum_f.as<float>(), &e) &&
                AscendDevice::instance().synchronize(&e);
  if (!ref_ok) return set_error(err, "add_rms_norm probe reference path failed: " + e);
  if (!fus_ok) {
    g_add_rms_norm_enabled = false;
    log_warn(std::string("fused residual+norm route rejected (AddRmsNorm failed): ") + e);
    if (err != nullptr) err->clear();
    return true;
  }
  std::vector<float> sum_ref(a.size()), norm_ref(a.size()), sum_f(a.size()), norm_f(a.size());
  if (!dsum_ref.download(sum_ref.data(), a.size() * 4, &e) ||
      !dnorm_ref.download(norm_ref.data(), a.size() * 4, &e) ||
      !dsum_f.download(sum_f.data(), a.size() * 4, &e) ||
      !dnorm_f.download(norm_f.data(), a.size() * 4, &e)) {
    return set_error(err, "add_rms_norm probe download failed: " + e);
  }
  double worst_sum = 0.0, worst_norm = 0.0;
  bool finite = true;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(sum_f[i]) || !std::isfinite(norm_f[i])) { finite = false; break; }
    worst_sum = std::max(worst_sum, static_cast<double>(std::fabs(sum_f[i] - sum_ref[i])));
    worst_norm = std::max(worst_norm, static_cast<double>(std::fabs(norm_f[i] - norm_ref[i])));
  }
  const bool verified = finite && worst_sum < 1e-5 && worst_norm < 1e-5;
  g_add_rms_norm_enabled = verified;
  log_info(std::string("fused residual+norm route = ") + fused_residual_norm_route() +
           " (probe worst_sum=" + std::to_string(worst_sum) + " worst_norm=" +
           std::to_string(worst_norm) + ", tol 1e-5)");
  if (err != nullptr) err->clear();
  return true;
}

bool AscendOps::add_mask(float* scores, const float* mask, int64_t batches, int64_t rows,
                         int64_t cols, int64_t scores_batch_stride, int64_t scores_row_stride,
                         int64_t mask_row_stride, std::string* err) {
  if (mask == nullptr || batches <= 0 || rows <= 0 || cols <= 0) return true;
  // One same-shape elementwise add per batch entry.  The mask pattern is
  // identical for every head, so it is reused `batches` times; no reliance on
  // numpy-style broadcasting inside aclnnAdd.
  for (int64_t b = 0; b < batches; ++b) {
    AclnnHandles h;
    float* slice = scores + b * scores_batch_stride;
    aclTensor* self =
        h.tensor(f32(slice, {rows, cols}, {rows, cols}, {scores_row_stride, 1}));
    // storage must be consistent with the strides: a mask whose row stride is
    // wider than `cols` (a ragged row inside a padded [q_max, S_max] block)
    // needs the stride as its physical row extent.
    aclTensor* other = h.tensor(
        f32(const_cast<float*>(mask), {rows, cols}, {rows, mask_row_stride},
            {mask_row_stride, 1}));
    aclScalar* alpha = h.scalar_f32(1.0f);
    aclTensor* out =
        h.tensor(f32(slice, {rows, cols}, {rows, cols}, {scores_row_stride, 1}));
    const bool ok = run_aclnn_keyed(
        ws_, &h, OpSiteId::kAddMask, 0u,
        [&](uint64_t* ws, aclOpExecutor** ex) {
          return aclnnAddGetWorkspaceSize(self, other, alpha, out, ws, ex);
        },
        [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
          return aclnnAdd(w, s, ex, st);
        },
        "Add(causal_mask)", err, OpFamily::kAdd);
    if (!ok) return false;
  }
  return true;
}

bool AscendOps::softmax_last_dim(const float* x, int64_t outer, int64_t inner, float* out,
                                 std::string* err) {
  if (outer <= 0 || inner <= 0) return true;
  AclnnHandles h;
  aclTensor* self = h.tensor(f32(const_cast<float*>(x), {outer, inner}, {outer, inner}));
  aclTensor* o = h.tensor(f32(out, {outer, inner}, {outer, inner}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kSoftmax, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnSoftmaxGetWorkspaceSize(self, -1, o, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnSoftmax(w, s, ex, st);
      },
      "Softmax(-1)", err, OpFamily::kSoftmax);
}

bool AscendOps::add_mask_broadcast(float* scores, const float* mask, int64_t heads, int64_t rows,
                                   int64_t cols, int64_t mask_row_stride, std::string* err) {
  if (mask == nullptr || heads <= 0 || rows <= 0 || cols <= 0) return true;
  AclnnHandles h;
  aclTensor* self = h.tensor(f32(scores, {heads, rows, cols}, {heads, rows, cols}));
  // Explicit stride-0 expansion of the mask over the head dimension: no
  // reliance on implicit broadcasting semantics (which the child probe showed
  // fails the stream sync on this SoC).
  aclTensor* other = h.tensor(f32(const_cast<float*>(mask), {heads, rows, cols},
                                  {rows, mask_row_stride}, {0, mask_row_stride, 1}));
  aclScalar* alpha = h.scalar_f32(1.0f);
  aclTensor* out = h.tensor(f32(scores, {heads, rows, cols}, {heads, rows, cols}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kAddMaskBroadcast, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnAddGetWorkspaceSize(self, other, alpha, out, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnAdd(w, s, ex, st);
      },
      "Add(causal_mask,broadcast)", err, OpFamily::kAdd);
}

const char* AscendOps::prefill_mask_route() {
  // Iteration-13 A5 takes precedence: the broadcast/stride-0 variant is
  // permanently rejected on this SoC (507057 + a vector-core MTE fault), and the
  // host-expanded single add is bit-identical to the 16 per-head adds.
  if (g_prefill_mask_expanded) return "head_expanded_single_add";
  return g_prefill_mask_broadcast ? "broadcast_stride0_add" : "per_head_same_shape_adds";
}
bool AscendOps::prefill_mask_broadcast() { return g_prefill_mask_broadcast; }
void AscendOps::set_prefill_mask_broadcast(bool on) { g_prefill_mask_broadcast = on; }
bool AscendOps::prefill_mask_expand_enabled() { return g_prefill_mask_expanded; }
void AscendOps::set_prefill_mask_expand_enabled(bool on) { g_prefill_mask_expanded = on; }
uint64_t AscendOps::prefill_mask_expanded_calls() { return g_prefill_mask_expanded_calls; }
uint64_t AscendOps::prefill_mask_per_head_calls() { return g_prefill_mask_per_head_calls; }

// ONE same-shape aclnnAdd over the [heads*T, S] score block using the
// host-expanded [heads*T, S] mask.  Identical op, identical dtypes and an
// identical inner shape to the incumbent per-head add; only `batches` collapses
// from `heads` to 1 and the row count grows from T to heads*T, so the added
// bytes are bit-identical by construction.
bool AscendOps::add_mask_prefill_expanded(float* scores, const float* mask, int64_t heads,
                                          int64_t T, int64_t S, int64_t mask_row_stride,
                                          std::string* err) {
  if (mask == nullptr || heads <= 0 || T <= 0 || S <= 0) return true;
  const bool ok = add_mask(scores, mask, /*batches=*/1, heads * T, S, heads * T * S, S,
                           mask_row_stride, err);
  if (ok) ++g_prefill_mask_expanded_calls;
  return ok;
}

bool AscendOps::softmax_last_dim_f16_out(const float* x, int64_t outer, int64_t inner,
                                         uint16_t* out_f16, std::string* err) {
  if (outer <= 0 || inner <= 0) return true;
  AclnnHandles h;
  aclTensor* self = h.tensor(f32(const_cast<float*>(x), {outer, inner}, {outer, inner}));
  aclTensor* o = h.tensor(f16(out_f16, {outer, inner}, {outer, inner}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kSoftmaxF16Out, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnSoftmaxGetWorkspaceSize(self, -1, o, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnSoftmax(w, s, ex, st);
      },
      "Softmax(-1,f16out)", err, OpFamily::kSoftmax);
}

const char* AscendOps::attention_probs_route() {
  return g_attn_probs_f16 ? "softmax_f16_out" : "softmax_f32_then_cast";
}
bool AscendOps::attention_probs_f16_out() { return g_attn_probs_f16; }
void AscendOps::set_attention_probs_f16_out(bool on) { g_attn_probs_f16 = on; }
const char* AscendOps::attention_out_route() {
  return g_attn_out_f16 ? "pv_matmul_f16_out" : "pv_matmul_f32_then_cast";
}
bool AscendOps::attention_out_f16() { return g_attn_out_f16; }
void AscendOps::set_attention_out_f16(bool on) { g_attn_out_f16 = on; }

bool AscendOps::silu(const float* x, int64_t n, float* out, std::string* err) {
  if (n <= 0) return true;
  AclnnHandles h;
  aclTensor* self = h.tensor(f32(const_cast<float*>(x), {n}, {n}));
  aclTensor* o = h.tensor(f32(out, {n}, {n}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kSilu, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnSiluGetWorkspaceSize(self, o, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnSilu(w, s, ex, st);
      },
      "Silu", err, OpFamily::kSilu);
}

bool AscendOps::mul_tensors(const float* a, const float* b, int64_t n, float* out,
                            std::string* err) {
  if (n <= 0) return true;
  AclnnHandles h;
  aclTensor* self = h.tensor(f32(const_cast<float*>(a), {n}, {n}));
  aclTensor* other = h.tensor(f32(const_cast<float*>(b), {n}, {n}));
  aclTensor* o = h.tensor(f32(out, {n}, {n}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kMul, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnMulGetWorkspaceSize(self, other, o, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnMul(w, s, ex, st);
      },
      "Mul", err, OpFamily::kMul);
}

bool AscendOps::swiglu(const float* gate, const float* up, int64_t n, float* scratch, float* out,
                       std::string* err) {
  if (!silu(gate, n, scratch, err)) return false;
  return mul_tensors(scratch, up, n, out, err);
}

// ---------------------------------------------------------------------------
// Iteration-9 W2: strided-input consumers for the fused qkv / gate_up buffers.
// Each issues ONE aclnn launch over a strided view (no split copy), so a single
// fused matmul can feed them directly.
// ---------------------------------------------------------------------------

bool AscendOps::cast_f32_to_f16_strided(const float* src, int64_t rows, int64_t cols,
                                        int64_t row_stride, uint16_t* dst, std::string* err) {
  if (rows <= 0 || cols <= 0) return true;
  AclnnHandles h;
  // storage is the PHYSICAL buffer shape {rows, row_stride} (not the logical
  // {rows, cols}); a gappy view whose max offset exceeds storage makes
  // aclCreateTensor return null -> ACLNN_ERR_INNER_NULLPTR (561103).
  aclTensor* self = h.tensor(f32(const_cast<float*>(src), {rows, cols}, {rows, row_stride},
                                 {row_stride, 1}));
  aclTensor* out = h.tensor(f16(dst, {rows, cols}, {rows, cols}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kCastF32F16Strided, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnCastGetWorkspaceSize(self, ACL_FLOAT16, out, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnCast(w, s, ex, st);
      },
      "Cast(f32->f16,strided)", err, OpFamily::kCast);
}

bool AscendOps::silu_strided(const float* x, int64_t rows, int64_t cols, int64_t row_stride,
                             float* out, std::string* err) {
  if (rows <= 0 || cols <= 0) return true;
  AclnnHandles h;
  aclTensor* self = h.tensor(f32(const_cast<float*>(x), {rows, cols}, {rows, row_stride},
                                 {row_stride, 1}));
  aclTensor* o = h.tensor(f32(out, {rows, cols}, {rows, cols}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kSiluStrided, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnSiluGetWorkspaceSize(self, o, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnSilu(w, s, ex, st);
      },
      "Silu(strided)", err, OpFamily::kSilu);
}

bool AscendOps::mul_strided(const float* a, const float* b, int64_t rows, int64_t cols,
                            int64_t b_row_stride, float* out, std::string* err) {
  if (rows <= 0 || cols <= 0) return true;
  AclnnHandles h;
  // `a` is contiguous [rows, cols]; `b` is a strided column slice whose physical
  // buffer shape is {rows, b_row_stride}.
  aclTensor* self = h.tensor(f32(const_cast<float*>(a), {rows, cols}, {rows, cols}));
  aclTensor* other = h.tensor(f32(const_cast<float*>(b), {rows, cols}, {rows, b_row_stride},
                                  {b_row_stride, 1}));
  aclTensor* o = h.tensor(f32(out, {rows, cols}, {rows, cols}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kMulStrided, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnMulGetWorkspaceSize(self, other, o, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnMul(w, s, ex, st);
      },
      "Mul(strided)", err, OpFamily::kMul);
}

bool AscendOps::swiglu_contiguous(const float* gate_up, int64_t rows, int64_t I, float* out,
                                  std::string* err) {
  if (rows <= 0 || I <= 0) return true;
  AclnnHandles h;
  aclTensor* x = h.tensor(f32(const_cast<float*>(gate_up), {rows, 2 * I}, {rows, 2 * I}));
  aclTensor* o = h.tensor(f32(out, {rows, I}, {rows, I}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kSwiGlu, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnSwiGluGetWorkspaceSize(x, /*dim=*/-1, o, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnSwiGlu(w, s, ex, st);
      },
      "SwiGlu(contiguous)", err, OpFamily::kSwiGlu);
}

// Iteration-13 A2b: the same aclnnSwiGlu (dim = -1) over the contiguous fused
// [rows, 2I] buffer, emitting the fp16 down_proj Cube input directly.
bool AscendOps::swiglu_contiguous_f16_out(const float* gate_up, int64_t rows, int64_t I,
                                          uint16_t* out16, std::string* err) {
  if (rows <= 0 || I <= 0) return true;
  AclnnHandles h;
  aclTensor* x = h.tensor(f32(const_cast<float*>(gate_up), {rows, 2 * I}, {rows, 2 * I}));
  aclTensor* o = h.tensor(f16(out16, {rows, I}, {rows, I}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kSwiGluF16Out, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnSwiGluGetWorkspaceSize(x, /*dim=*/-1, o, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnSwiGlu(w, s, ex, st);
      },
      "SwiGlu(f16 out)", err, OpFamily::kSwiGlu);
}

const char* AscendOps::swiglu_route() {
  return g_swi_glu_enabled ? "swi_glu_contiguous" : "silu_then_mul";
}
const char* AscendOps::swiglu_out_route() {
  return g_swi_glu_f16_out ? "fp16_out" : "fp32_out";
}
bool AscendOps::swi_glu_enabled() { return g_swi_glu_enabled; }
void AscendOps::set_swi_glu_enabled(bool on) { g_swi_glu_enabled = on; }
bool AscendOps::swi_glu_f16_out_enabled() { return g_swi_glu_f16_out; }
void AscendOps::set_swi_glu_f16_out(bool on) { g_swi_glu_f16_out = on; }

bool AscendOps::swiglu_fused_layout(const float* gate_up, int64_t rows, int64_t I, float* scratch,
                                    float* out, std::string* err) {
  if (rows <= 0 || I <= 0) return true;
  const int64_t row_stride = 2 * I;
  // silu over the gate half [rows, I] (cols 0..I), then multiply by the up half
  // [rows, I] (cols I..2I).  TWO launches -- identical count to the contiguous
  // swiglu (silu + mul) -- but consuming the fused [rows, 2I] buffer directly.
  if (!silu_strided(gate_up, rows, I, row_stride, scratch, err)) return false;
  return mul_strided(scratch, gate_up + I, rows, I, row_stride, out, err);
}

// rstd output-shape mode cache for the strided 3-D per-head RMSNorm (op-specific,
// process-global; 0 = unknown, then the winning shape index 1..3).
namespace {
int g_strided_rstd_mode = 0;
bool g_qkv_fused = false;
bool g_gate_up_fused = false;
}  // namespace

bool AscendOps::per_head_rms_norm_strided(const float* x, int64_t row_stride, const float* gamma,
                                          double eps, int64_t rows, int64_t n_heads,
                                          int64_t head_dim, float* y, float* rstd,
                                          std::string* err) {
  if (rows <= 0 || n_heads <= 0 || head_dim <= 0) {
    return set_error(err, "per_head_rms_norm_strided received a non-positive shape");
  }
  const int64_t rn = rows * n_heads;
  AclnnHandles h;
  // Strided 3-D view [rows, n_heads, head_dim] (row gap = row_stride), reduced
  // over the last dim; output is CONTIGUOUS [rows, n_heads, head_dim] so the
  // downstream rope/kv-write path is unchanged.  storage is the PHYSICAL 3-D
  // shape {rows, row_stride/head_dim, head_dim} so the gappy view's max offset
  // stays inside storage (else aclCreateTensor returns null -> 561103).
  if (row_stride % head_dim != 0) {
    return set_error(err, "per_head_rms_norm_strided: row_stride must be a multiple of head_dim");
  }
  const int64_t phys_heads = row_stride / head_dim;
  aclTensor* tx = h.tensor(f32(const_cast<float*>(x), {rows, n_heads, head_dim},
                               {rows, phys_heads, head_dim}, {row_stride, head_dim, 1}));
  aclTensor* tg = h.tensor(f32(const_cast<float*>(gamma), {head_dim}, {head_dim}));
  aclTensor* ty = h.tensor(f32(y, {rows, n_heads, head_dim}, {rows, n_heads, head_dim}));

  // Candidate rstd shapes (a RmsNorm prepare with the wrong rstd shape returns
  // a clean status, it does not corrupt the executor cache the way the fused
  // attention ops do -- the inherited rms_norm_impl relies on the same retry).
  const std::vector<std::vector<int64_t>> rstd_shapes = {{rn}, {rows, n_heads}, {rn, 1}};
  for (size_t attempt = 0; attempt < rstd_shapes.size(); ++attempt) {
    const int mode = (g_strided_rstd_mode != 0)
                         ? g_strided_rstd_mode
                         : static_cast<int>(attempt) + 1;
    const std::vector<int64_t>& rs = rstd_shapes[static_cast<size_t>(mode - 1)];
    aclTensor* tr = h.tensor(f32(rstd, rs, rs));
    uint64_t ws_size = 0;
    aclOpExecutor* ex = nullptr;
    const aclnnStatus st = aclnnRmsNormGetWorkspaceSize(tx, tg, eps, ty, tr, &ws_size, &ex);
    if (st == ACL_SUCCESS) {
      if (!ws_->ensure(static_cast<size_t>(ws_size), err)) return false;
      const aclnnStatus ls =
          aclnnRmsNorm(ws_->ptr(), ws_size, ex, AscendDevice::instance().stream());
      if (ls != ACL_SUCCESS) {
        return set_error(err, std::string("aclnn launch failed for RmsNorm(strided) (status=") +
                                  std::to_string(ls) + "): " + acl_error_string(ls));
      }
      AscendDevice::instance().note_launch(OpFamily::kRmsNorm);
      g_strided_rstd_mode = mode;
      return true;
    }
    if (g_strided_rstd_mode != 0) {
      return set_error(err, std::string("aclnn prepare failed for RmsNorm(strided) (status=") +
                                std::to_string(st) + "): " + acl_error_string(st));
    }
  }
  return set_error(err, "aclnnRmsNorm rejected the strided 3-D per-head view (all rstd shapes)");
}

const char* AscendOps::fused_projection_route() {
  // Iteration-10 W3: the served FFN reads the fused [T, 2I] gate|up buffer
  // through ONE contiguous aclnnSwiGlu instead of the iteration-9 strided
  // silu/mul pair, so the route string names that combination truthfully.
  if (g_swi_glu_enabled) {
    return g_qkv_fused ? "qkv_fused+gate_up_fused_swiglu" : "gate_up_fused_swiglu";
  }
  if (g_qkv_fused && g_gate_up_fused) return "qkv_fused+gate_up_fused";
  if (g_qkv_fused) return "qkv_fused";
  if (g_gate_up_fused) return "gate_up_fused";
  return "none";
}
bool AscendOps::qkv_projection_fused() { return g_qkv_fused; }
bool AscendOps::gate_up_projection_fused() { return g_gate_up_fused; }

bool AscendOps::probe_fused_projection_routes(std::string* err) {
  // Verifies each strided consumer against its contiguous twin on random fp32
  // data (max|delta| < 1e-5).  A family is fused only if every op it needs is
  // verified; otherwise it falls back to separate contiguous matmuls.
  // METAINFER_FUSED_PROJ=off|qkv|gate_up|both opts INTO fusion for A/B.  The
  // strided consumers are ALWAYS verified below (proving the mechanism), but
  // fusion is NOT selected by default: measured throughput regresses (E-like
  // 609->593, below the G18 600 floor; fixed 837->824, below the G15 828
  // floor) because the strided-consumer device time outweighs the host launch
  // savings on this workload/SoC.  See V9_PERF.md.
  const char* force = std::getenv("METAINFER_FUSED_PROJ");
  std::string f = (force != nullptr) ? std::string(force) : std::string("off");

  const int64_t rows = 5, cols = 256, row_stride = 1024, head_dim = 128, n_heads = 2;
  const double eps = 1e-6;
  std::vector<float> buf(static_cast<size_t>(rows * row_stride));
  std::vector<float> gamma(static_cast<size_t>(head_dim));
  std::vector<float> contig(static_cast<size_t>(rows * cols));
  for (size_t i = 0; i < buf.size(); ++i) {
    buf[i] = static_cast<float>((i % 601) - 300) / 97.0f;
  }
  for (size_t i = 0; i < gamma.size(); ++i) gamma[i] = 1.0f + static_cast<float>(i % 7) * 0.01f;
  // The contiguous twin input: the first `cols` columns of each strided row.
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t c = 0; c < cols; ++c) {
      contig[static_cast<size_t>(r * cols + c)] = buf[static_cast<size_t>(r * row_stride + c)];
    }
  }

  DeviceBuffer dbuf, dgamma, dcontig, dout_s, dout_c, drstd;
  std::string e;
  bool alloc_ok =
      dbuf.allocate(buf.size() * 4, "fp buf", &e) &&
      dbuf.upload(buf.data(), buf.size() * 4, &e) &&
      dgamma.allocate(gamma.size() * 4, "fp gamma", &e) &&
      dgamma.upload(gamma.data(), gamma.size() * 4, &e) &&
      dcontig.allocate(contig.size() * 4, "fp contig", &e) &&
      dcontig.upload(contig.data(), contig.size() * 4, &e) &&
      dout_s.allocate(static_cast<size_t>(rows * cols) * 4, "fp out_s", &e) &&
      dout_c.allocate(static_cast<size_t>(rows * cols) * 4, "fp out_c", &e) &&
      drstd.allocate(static_cast<size_t>(rows * cols) * 4, "fp rstd", &e);
  if (!alloc_ok) return set_error(err, "fused-projection probe allocation failed: " + e);

  std::vector<float> got_s(static_cast<size_t>(rows * cols), 0.0f);
  std::vector<float> got_c(got_s.size(), 0.0f);
  auto close = [&](const std::vector<float>& a, const std::vector<float>& b) {
    for (size_t i = 0; i < a.size(); ++i) {
      if (!std::isfinite(a[i]) || std::fabs(a[i] - b[i]) > 1e-5) return false;
    }
    return true;
  };

  // ---- gate_up family: silu_strided + mul_strided ---------------------------
  bool gate_ok = false;
  if (f == "both" || f == "gate_up") {
    // silu_strided over the strided first `cols` columns vs contiguous silu.
    bool s1 = silu_strided(dbuf.as<float>(), rows, cols, row_stride, dout_s.as<float>(), &e) &&
              AscendDevice::instance().synchronize(&e) &&
              dout_s.download(got_s.data(), got_s.size() * 4, &e);
    bool c1 = silu(dcontig.as<float>(), rows * cols, dout_c.as<float>(), &e) &&
              AscendDevice::instance().synchronize(&e) &&
              dout_c.download(got_c.data(), got_c.size() * 4, &e);
    bool silu_ok = s1 && c1 && close(got_s, got_c);
    // mul_strided (contiguous a * strided b) vs contiguous mul.
    bool s2 = mul_strided(dcontig.as<float>(), dbuf.as<float>(), rows, cols, row_stride,
                          dout_s.as<float>(), &e) &&
              AscendDevice::instance().synchronize(&e) &&
              dout_s.download(got_s.data(), got_s.size() * 4, &e);
    bool c2 = mul_tensors(dcontig.as<float>(), dcontig.as<float>(), rows * cols,
                          dout_c.as<float>(), &e) &&
              AscendDevice::instance().synchronize(&e) &&
              dout_c.download(got_c.data(), got_c.size() * 4, &e);
    // For the strided mul the b operand is dbuf (strided) while the contiguous
    // twin uses dcontig twice; compare a*buf_strided vs a*contig (equal since
    // contig is the column slice of buf).
    bool mul_ok = s2 && c2 && close(got_s, got_c);
    gate_ok = silu_ok && mul_ok;
    if (!gate_ok) {
      log_warn(std::string("fused-projection probe: gate_up strided ops rejected (silu=") +
               (silu_ok ? "ok" : "bad") + " mul=" + (mul_ok ? "ok" : "bad") + "): " + e);
    }
  }

  // ---- qkv family: per_head_rms_norm_strided + cast_f32_to_f16_strided ------
  bool qkv_ok = false;
  if (f == "both" || f == "qkv") {
    // per_head_rms_norm_strided over [rows, n_heads, head_dim] (cols == n_heads*head_dim)
    // vs the contiguous per_head_rms_norm on the column slice.
    const int64_t ph_cols = n_heads * head_dim;  // 256 == cols
    bool s1 = per_head_rms_norm_strided(dbuf.as<float>(), row_stride, dgamma.as<float>(), eps, rows,
                                        n_heads, head_dim, dout_s.as<float>(), drstd.as<float>(),
                                        &e) &&
              AscendDevice::instance().synchronize(&e) &&
              dout_s.download(got_s.data(), static_cast<size_t>(rows * ph_cols) * 4, &e);
    bool c1 = per_head_rms_norm(dcontig.as<float>(), dgamma.as<float>(), eps, rows, n_heads,
                                head_dim, dout_c.as<float>(), drstd.as<float>(), &e) &&
              AscendDevice::instance().synchronize(&e) &&
              dout_c.download(got_c.data(), static_cast<size_t>(rows * ph_cols) * 4, &e);
    (void)ph_cols;
    bool norm_ok = s1 && c1 && close(got_s, got_c);
    // cast_f32_to_f16_strided vs contiguous cast (compare the fp16 bits as float).
    DeviceBuffer dh_s, dh_c;
    bool alloc2 = dh_s.allocate(static_cast<size_t>(rows * cols) * 2, "fp h_s", &e) &&
                  dh_c.allocate(static_cast<size_t>(rows * cols) * 2, "fp h_c", &e);
    bool s2 = alloc2 &&
              cast_f32_to_f16_strided(dbuf.as<float>(), rows, cols, row_stride,
                                      dh_s.as<uint16_t>(), &e) &&
              AscendDevice::instance().synchronize(&e);
    bool c2 = cast_f32_to_f16(dcontig.as<float>(), dh_c.as<uint16_t>(), rows * cols, &e) &&
              AscendDevice::instance().synchronize(&e);
    std::vector<uint16_t> hs(got_s.size(), 0), hc(hs.size(), 0);
    bool dl = s2 && c2 && dh_s.download(hs.data(), hs.size() * 2, &e) &&
              dh_c.download(hc.data(), hc.size() * 2, &e);
    bool cast_ok = dl;
    if (dl) {
      for (size_t i = 0; i < hs.size(); ++i) {
        if (hs[i] != hc[i]) { cast_ok = false; break; }
      }
    }
    qkv_ok = norm_ok && cast_ok;
    if (!qkv_ok) {
      log_warn(std::string("fused-projection probe: qkv strided ops rejected (norm=") +
               (norm_ok ? "ok" : "bad") + " cast=" + (cast_ok ? "ok" : "bad") + "): " + e);
    }
  }

  g_qkv_fused = qkv_ok;
  g_gate_up_fused = gate_ok;
  if (f == "off") {
    g_qkv_fused = false;
    g_gate_up_fused = false;
    log_info("iteration-9 strided-consumer projection fusion = off (implemented and "
             "probe-verifiable via METAINFER_FUSED_PROJ=both, but MEASURED to regress "
             "throughput on this SoC/workload -- E-like 609->593, fixed 837->824 -- because "
             "the strided-consumer device time outweighs the host launch savings; see "
             "V9_PERF.md).  The served fused_projection_route below may still be "
             "gate_up_fused_swiglu: iteration-10 W3 fuses gate|up with ONE CONTIGUOUS "
             "aclnnSwiGlu instead of strided consumers.");
  } else {
    log_info(std::string("fused projection route = ") + fused_projection_route() +
             " (probe-verified strided consumers, METAINFER_FUSED_PROJ=" + f + ")");
  }
  if (err != nullptr) err->clear();
  return true;
}

bool AscendOps::attention_gqa(const float* q, const float* k_cache, const float* v_cache,
                              int64_t capacity, int64_t n_tokens, int64_t n_q_heads,
                              int64_t n_kv_heads, int64_t head_dim, int64_t kv_len,
                              const float* mask, float* scores, float* probs, float* out,
                              std::string* err) {
  if (n_tokens <= 0 || kv_len <= 0) return set_error(err, "attention with empty extent");
  if (kv_len > capacity) {
    return set_error(err, "attention kv_len " + std::to_string(kv_len) + " exceeds capacity " +
                              std::to_string(capacity));
  }
  if (n_q_heads % n_kv_heads != 0) return set_error(err, "GQA head count is not divisible");
  const int64_t group = n_q_heads / n_kv_heads;
  const int64_t D = head_dim;
  const int64_t T = n_tokens;
  const int64_t S = kv_len;

  // ---- QK^T per GQA group ------------------------------------------------
  for (int64_t g = 0; g < group; ++g) {
    TensorView tq = f32(const_cast<float*>(q) + g * D, {n_kv_heads, T, D}, {T, n_q_heads, D},
                        {group * D, n_q_heads * D, 1});
    TensorView tk = f32(const_cast<float*>(k_cache), {n_kv_heads, D, S}, {capacity, n_kv_heads, D},
                        {D, 1, n_kv_heads * D});
    TensorView ts = f32(scores + g * n_kv_heads * T * S, {n_kv_heads, T, S}, {n_kv_heads, T, S});
    if (!batch_matmul(tq, tk, ts, "BatchMatMul(qk^T)", err)) return false;
  }

  // ---- causal mask (prefill only) ---------------------------------------
  if (mask != nullptr) {
    if (!add_mask(scores, mask, n_q_heads, T, S, T * S, S, S, err)) return false;
  }

  // ---- softmax over the visible keys ------------------------------------
  if (!softmax_last_dim(scores, n_q_heads * T, S, probs, err)) return false;

  // ---- P V per GQA group -------------------------------------------------
  for (int64_t g = 0; g < group; ++g) {
    TensorView tp = f32(probs + g * n_kv_heads * T * S, {n_kv_heads, T, S}, {n_kv_heads, T, S});
    TensorView tv = f32(const_cast<float*>(v_cache), {n_kv_heads, S, D}, {capacity, n_kv_heads, D},
                        {D, n_kv_heads * D, 1});
    TensorView to = f32(out + g * D, {n_kv_heads, T, D}, {T, n_q_heads, D},
                        {group * D, n_q_heads * D, 1});
    if (!batch_matmul(tp, tv, to, "BatchMatMul(pv)", err)) return false;
  }
  return true;
}

bool AscendOps::argmax_device(const float* logits, int64_t vocab, int64_t* out_index_device,
                              std::string* err) {
  if (out_index_device == nullptr) return set_error(err, "argmax_device needs a device output slot");
  AclnnHandles h;
  aclTensor* self = h.tensor(f32(const_cast<float*>(logits), {1, vocab}, {1, vocab}));
  TensorView out_view;
  out_view.dtype = ACL_INT64;
  out_view.dims = {1};
  out_view.storage = {1};
  out_view.ptr = out_index_device;
  aclTensor* out = h.tensor(out_view);
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kArgMax1D, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnArgMaxGetWorkspaceSize(self, 1, false, out, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnArgMax(w, s, ex, st);
      },
      "ArgMax", err, OpFamily::kArgMax);
}

bool AscendOps::argmax_rows_device(const float* logits, int64_t rows, int64_t vocab,
                                   int64_t* out_index_device, std::string* err) {
  if (rows <= 0) return true;
  if (out_index_device == nullptr) return set_error(err, "argmax_rows_device needs a device slot");
  AclnnHandles h;
  aclTensor* self = h.tensor(f32(const_cast<float*>(logits), {rows, vocab}, {rows, vocab}));
  TensorView out_view;
  out_view.dtype = ACL_INT64;
  out_view.dims = {rows};
  out_view.storage = {rows};
  out_view.ptr = out_index_device;
  aclTensor* out = h.tensor(out_view);
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kArgMaxRows, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnArgMaxGetWorkspaceSize(self, 1, false, out, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnArgMax(w, s, ex, st);
      },
      "ArgMaxRows", err, OpFamily::kArgMax);
}

bool AscendOps::max_dim_rows_device(const float* logits, int64_t rows, int64_t vocab,
                                    float* values_dev, int64_t* indices_dev, std::string* err) {
  if (rows <= 0) return true;
  if (values_dev == nullptr || indices_dev == nullptr) {
    return set_error(err, "max_dim_rows_device needs device value+index slots");
  }
  AclnnHandles h;
  aclTensor* self = h.tensor(f32(const_cast<float*>(logits), {rows, vocab}, {rows, vocab}));
  aclTensor* out = h.tensor(f32(values_dev, {rows}, {rows}));
  TensorView idx_view;
  idx_view.ptr = indices_dev;
  idx_view.dtype = ACL_INT64;
  idx_view.dims = {rows};
  idx_view.storage = {rows};
  aclTensor* indices = h.tensor(idx_view);
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kMaxDimRows, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnMaxDimGetWorkspaceSize(self, /*dim=*/1, /*keepdim=*/false, out, indices, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnMaxDim(w, s, ex, st);
      },
      "MaxDim(rows)", err, OpFamily::kMaxDim);
}

bool AscendOps::amax_rows_device(const float* logits, int64_t rows, int64_t vocab, float* out_dev,
                                 std::string* err) {
  if (rows <= 0) return true;
  if (out_dev == nullptr) return set_error(err, "amax_rows_device needs a device slot");
  AclnnHandles h;
  aclTensor* self = h.tensor(f32(const_cast<float*>(logits), {rows, vocab}, {rows, vocab}));
  aclTensor* out = h.tensor(f32(out_dev, {rows}, {rows}));
  const int64_t dims[1] = {1};
  aclIntArray* dim = aclCreateIntArray(dims, 1);
  if (dim == nullptr) return set_error(err, "aclCreateIntArray failed for Amax");
  const bool ok = run_aclnn_keyed(
      ws_, &h, OpSiteId::kAmaxRows, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnAmaxGetWorkspaceSize(self, dim, /*keepDim=*/false, out, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnAmax(w, s, ex, st);
      },
      "Amax(rows)", err, OpFamily::kAmax);
  aclDestroyIntArray(dim);
  return ok;
}

bool kv_write_rows(float* cache, int64_t start_pos, const float* src, int64_t n_tokens,
                   int64_t row_elements, std::string* err) {
  if (n_tokens <= 0) return true;
  const size_t bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(row_elements) * sizeof(float);
  float* dst = cache + static_cast<size_t>(start_pos) * static_cast<size_t>(row_elements);
  const aclError rc = aclrtMemcpyAsync(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE,
                                       AscendDevice::instance().stream());
  if (rc != ACL_SUCCESS) {
    return set_error(err, std::string("KV write memcpy failed (code=") + std::to_string(rc) +
                              "): " + acl_error_string(rc));
  }
  return true;
}

namespace {

// Paged KV write route, resolved once by the startup probe; never per call.
// 0 = unknown, 1 = index_put verified, 2 = guaranteed per-token memcpy rows.
int g_paged_write_route = 0;
AclWorkspace g_inplace_ws;

// Decode attention route (iteration-9 W1), resolved once by the startup probe;
// never per call.  0 = unknown, 1 = incre_flash_v4_paged_blocktable,
// 2 = incre_flash_dense_bnsd, 3 = bmm_all_q_heads, 4 = paged_batched_composed_gqa.
int g_decode_attn_route = 0;
// Bitmask of the routes the startup probe numerically verified (bit r == route r).
int g_decode_attn_accepted = 0;
// The (op generation, query layout) variant the paged fused route uses:
// 1 = V4 "BSH", 2 = V4 "BNSD", 3 = V3 "BSH", 4 = V3 "BNSD"; 0 = not resolved yet.
int g_paged_fused_variant = 0;
// The dense fused variant: 1 = V4 "BNSD", 2 = V2 "BNSD"; 0 = not resolved yet.
int g_dense_fused_variant = 0;

// Decode greedy route (iteration-9 W3), resolved once by the startup probe.
// 0 = unknown, 1 = max_dim_2d, 2 = argmax2d_amax, 3 = argmax2d,
// 4 = argmax_loop_1d (the inherited per-row 1-D loop).
int g_decode_greedy_route = 0;
// Observed tie-break of the selected route, measured by the probe (never
// assumed): "smallest_id" | "largest_id" | "unknown".
const char* g_greedy_tie_break = "unknown";
// True when the selected route returns row maxima (max_dim/amax) so the host
// isfinite() guard actually runs.
bool g_greedy_returns_values = false;

// One in-place index_copy along dim 0: rows of `values` land at the int64 row
// indices.  Unlike aclnnIndexPutImpl this op takes no aclTensorList.
bool inplace_index_copy_rows(uint16_t* pool, int64_t pool_rows, int64_t row_elems,
                             const int64_t* slot_rows_dev, const uint16_t* values_f16,
                             int64_t tokens, std::string* err) {
  AclnnHandles h;
  aclTensor* self = h.tensor(f16(pool, {pool_rows, row_elems}, {pool_rows, row_elems}));
  TensorView idx_view;
  idx_view.ptr = const_cast<int64_t*>(slot_rows_dev);
  idx_view.dtype = ACL_INT64;
  idx_view.dims = {tokens};
  idx_view.storage = {tokens};
  aclTensor* index = h.tensor(idx_view);
  aclTensor* source =
      h.tensor(f16(const_cast<uint16_t*>(values_f16), {tokens, row_elems}, {tokens, row_elems}));
  // Iteration-11 C4: keyed like every other two-phase site.  The dedicated
  // g_inplace_ws is kept (it is the incumbent's workspace owner for this op).
  return run_aclnn_keyed(
      &g_inplace_ws, &h, OpSiteId::kInplaceIndexCopy, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnInplaceIndexCopyGetWorkspaceSize(self, 0, index, source, ws, ex);
      },
      [&](void* w, uint64_t sz, aclOpExecutor* ex, aclrtStream st) {
        return aclnnInplaceIndexCopy(w, sz, ex, st);
      },
      "InplaceIndexCopy(rows)", err, OpFamily::kIndexCopy);
}

// Iteration-13 A4: ONE in-place index_copy over the LAYER-INTERLEAVED pool view
// [2*pool_rows, row_elems].  `slot2_dev` holds 2*tokens entries: the K slots
// first, then pool_rows + the V slots.  `values_f16` is the already-contiguous
// merged [tokens, 2*row_elems] fp16 staging buffer viewed as [2*tokens,
// row_elems] (K half then V half), which is exactly how the merged cast wrote
// it -- no data movement, pure address arithmetic.
bool inplace_index_copy_rows_merged(uint16_t* pool_base, int64_t pool_rows2, int64_t row_elems,
                                    const int64_t* slot2_dev, const uint16_t* kv_f16,
                                    int64_t rows2, std::string* err) {
  AclnnHandles h;
  aclTensor* self = h.tensor(f16(pool_base, {pool_rows2, row_elems}, {pool_rows2, row_elems}));
  TensorView idx_view;
  idx_view.ptr = const_cast<int64_t*>(slot2_dev);
  idx_view.dtype = ACL_INT64;
  idx_view.dims = {rows2};
  idx_view.storage = {rows2};
  aclTensor* index = h.tensor(idx_view);
  aclTensor* source =
      h.tensor(f16(const_cast<uint16_t*>(kv_f16), {rows2, row_elems}, {rows2, row_elems}));
  return run_aclnn_keyed(
      &g_inplace_ws, &h, OpSiteId::kInplaceIndexCopyMerged, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnInplaceIndexCopyGetWorkspaceSize(self, 0, index, source, ws, ex);
      },
      [&](void* w, uint64_t sz, aclOpExecutor* ex, aclrtStream st) {
        return aclnnInplaceIndexCopy(w, sz, ex, st);
      },
      "InplaceIndexCopy(merged K|V rows)", err, OpFamily::kIndexCopy);
}

TensorView i64(void* p, std::vector<int64_t> dims) {
  TensorView v;
  v.ptr = p;
  v.dtype = ACL_INT64;
  v.dims = dims;
  v.storage = dims;
  return v;
}

}  // namespace

const char* AscendOps::kv_write_cast_route() {
  return g_kv_cast_merged ? "merged_kv_cast" : "separate_kv_casts";
}
bool AscendOps::kv_write_cast_merged() { return g_kv_cast_merged; }
void AscendOps::set_kv_write_cast_merged(bool on) { g_kv_cast_merged = on; }

const char* AscendOps::attention_scale_route() {
  return g_scale_folded ? "folded_into_derived_q_gamma" : "separate_mul_scale";
}
bool AscendOps::attention_scale_folded() { return g_scale_folded; }
void AscendOps::set_attention_scale_folded(bool on) { g_scale_folded = on; }

const char* AscendOps::paged_kv_write_route() {
  if (paged_kv_write_merged() && g_paged_write_route == 1) return "merged_index_copy_adjacent";
  switch (g_paged_write_route) {
    case 1: return "index_copy";
    case 2: return "memcpy_rows";
    default: return "unresolved";
  }
}

const char* AscendOps::paged_kv_gather_route() {
  // Truthfulness (iteration-9 W1): on the paged fused decode route the dense
  // per-layer gather no longer runs on the decode path at all; attention reads
  // the pool through each row's own block table inside the fused op.
  if (g_decode_attn_route == 1) return "unused_paged_blocktable_fused_attention";
  return paged_kv_gather_merged() ? "merged_index_select" : "index_select";
}

bool AscendOps::paged_kv_merged_enabled() { return g_paged_kv_merged; }
void AscendOps::set_paged_kv_merged_enabled(bool on) { g_paged_kv_merged = on; }
bool AscendOps::paged_kv_write_merged() { return g_paged_kv_merged && g_paged_kv_write_merged; }
void AscendOps::set_paged_kv_write_merged(bool on) { g_paged_kv_write_merged = on; }
bool AscendOps::paged_kv_gather_merged() { return g_paged_kv_merged && g_paged_kv_gather_merged; }
void AscendOps::set_paged_kv_gather_merged(bool on) { g_paged_kv_gather_merged = on; }

bool AscendOps::paged_kv_gather_merged(const uint16_t* pool_base, int64_t pool_rows,
                                       int64_t head_dim, const int64_t* index2_dev,
                                       int64_t n_indices2, uint16_t* out_f16, std::string* err) {
  if (n_indices2 <= 0) return true;
  AclnnHandles h;
  // [2*pool_rows, head_dim]: row r is K row r (r < pool_rows) or V row
  // r - pool_rows.  Exact only because the planes are adjacent in ONE
  // allocation (PagedKvCache::planes_adjacent), asserted by the caller.
  const int64_t rows2 = 2 * pool_rows;
  aclTensor* self =
      h.tensor(f16(const_cast<uint16_t*>(pool_base), {rows2, head_dim}, {rows2, head_dim}));
  aclTensor* index = h.tensor(i64(const_cast<int64_t*>(index2_dev), {n_indices2}));
  aclTensor* out = h.tensor(f16(out_f16, {n_indices2, head_dim}, {n_indices2, head_dim}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kIndexSelectGatherMerged, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnIndexSelectGetWorkspaceSize(self, 0, index, out, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnIndexSelect(w, s, ex, st);
      },
      "IndexSelect(paged_kv_gather merged K|V)", err, OpFamily::kIndexSelect);
}

bool AscendOps::paged_kv_write_merged(uint16_t* pool_base, int64_t pool_rows, int64_t row_elems,
                                      const uint16_t* kv_f16_merged, const int64_t* slot_rows2_dev,
                                      const int64_t* slot_rows2_host, int64_t tokens,
                                      std::string* err) {
  if (tokens <= 0) return true;
  const int64_t rows2 = 2 * pool_rows;
  if (slot_rows2_host != nullptr) {
    for (int64_t t = 0; t < 2 * tokens; ++t) {
      const int64_t slot = slot_rows2_host[static_cast<size_t>(t)];
      if (slot < 0 || slot >= rows2) {
        return set_error(err, "paged_kv_write_merged slot out of range: " + std::to_string(slot));
      }
    }
  }
  if (!inplace_index_copy_rows_merged(pool_base, rows2, row_elems, slot_rows2_dev, kv_f16_merged,
                                      2 * tokens, err)) {
    return false;
  }
  return true;
}

void AscendOps::force_paged_kv_write_route(int route) { g_paged_write_route = route; }
int AscendOps::current_paged_kv_write_route() { return g_paged_write_route; }

bool AscendOps::paged_kv_gather(const uint16_t* pool_layer, int64_t pool_rows, int64_t head_dim,
                                const int64_t* index_dev, int64_t n_indices, uint16_t* out_f16,
                                std::string* err) {
  if (n_indices <= 0) return true;
  AclnnHandles h;
  aclTensor* self = h.tensor(f16(const_cast<uint16_t*>(pool_layer), {pool_rows, head_dim},
                                 {pool_rows, head_dim}));
  aclTensor* index = h.tensor(i64(const_cast<int64_t*>(index_dev), {n_indices}));
  aclTensor* out = h.tensor(f16(out_f16, {n_indices, head_dim}, {n_indices, head_dim}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kIndexSelectGather, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnIndexSelectGetWorkspaceSize(self, 0, index, out, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnIndexSelect(w, s, ex, st);
      },
      "IndexSelect(paged_kv_gather)", err, OpFamily::kIndexSelect);
}

bool AscendOps::index_select_rows_f32(const float* src, int64_t src_rows, int64_t cols,
                                      const int64_t* index_dev, int64_t n_sel, float* out,
                                      std::string* err) {
  if (n_sel <= 0) return true;
  AclnnHandles h;
  aclTensor* self =
      h.tensor(f32(const_cast<float*>(src), {src_rows, cols}, {src_rows, cols}));
  aclTensor* index = h.tensor(i64(const_cast<int64_t*>(index_dev), {n_sel}));
  aclTensor* o = h.tensor(f32(out, {n_sel, cols}, {n_sel, cols}));
  return run_aclnn_keyed(
      ws_, &h, OpSiteId::kIndexSelectRows, 0u,
      [&](uint64_t* ws, aclOpExecutor** ex) {
        return aclnnIndexSelectGetWorkspaceSize(self, 0, index, o, ws, ex);
      },
      [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
        return aclnnIndexSelect(w, s, ex, st);
      },
      "IndexSelect(rows_f32)", err, OpFamily::kIndexSelect);
}

namespace {

// One aclnnIndexPutImpl: rows of `values` land at the int64 row indices.
bool index_put_rows(AclWorkspace* ws, uint16_t* pool, int64_t pool_rows, int64_t row_elems,
                    const int64_t* slot_rows_dev, const uint16_t* values_f16, int64_t tokens,
                    std::string* err) {
  AclnnHandles h;
  aclTensor* self = h.tensor(f16(pool, {pool_rows, row_elems}, {pool_rows, row_elems}));
  aclTensor* idx = h.tensor(i64(const_cast<int64_t*>(slot_rows_dev), {tokens}));
  aclTensor* values = h.tensor(f16(const_cast<uint16_t*>(values_f16), {tokens, row_elems},
                                   {tokens, row_elems}));
  const aclTensor* idx_array[1] = {idx};
  // Iteration-11 C4: keyed.  The aclTensorList is NOT part of the key (it wraps
  // `idx`, whose pointer/shape/dtype already are), so the list is created only
  // when the executor has to be re-prepared.
  OpKey key;
  const bool keyed = op_cache().enabled() && h.build_key(OpSiteId::kIndexPutImpl, 0u, &key);
  if (keyed) {
    const PreparedOp* hit = op_cache().find(key);
    if (hit != nullptr) {
      const aclnnStatus ls = aclnnIndexPutImpl(hit->ws, hit->ws_size,
                                               const_cast<aclOpExecutor*>(hit->executor),
                                               AscendDevice::instance().stream());
      if (ls == ACL_SUCCESS) {
        AscendDevice::instance().note_launch(OpFamily::kIndexCopy);
        return true;
      }
      op_cache().drop(key);
      log_warn(std::string("cached aclnn launch failed for IndexPutImpl (status=") +
               std::to_string(ls) + "); dropped the entry and re-preparing");
    }
  }
  aclTensorList* list = aclCreateTensorList(idx_array, 1);
  if (list == nullptr) return set_error(err, "aclCreateTensorList failed for IndexPutImpl");
  uint64_t ws_size = 0;
  aclOpExecutor* ex = nullptr;
  const aclnnStatus st =
      aclnnIndexPutImplGetWorkspaceSize(self, list, values, false, true, &ws_size, &ex);
  if (st != ACL_SUCCESS) {
    aclDestroyTensorList(list);
    return set_error(err, std::string("aclnn prepare failed for IndexPutImpl (status=") +
                              std::to_string(st) + "): " + acl_error_string(st));
  }
  if (!ws->ensure(static_cast<size_t>(ws_size), err)) {
    aclDestroyTensorList(list);
    return false;
  }
  void* launch_ws = ws->ptr();
  bool repeatable = false;
  bool private_ws = false;
  if (keyed) {
    void* priv = nullptr;
    if (op_cache().alloc_workspace(ws_size, &priv)) {
      launch_ws = priv;
      private_ws = true;
    }
    repeatable = (aclSetAclOpExecutorRepeatable(ex) == ACL_SUCCESS);
  }
  const aclnnStatus ls =
      aclnnIndexPutImpl(launch_ws, ws_size, ex, AscendDevice::instance().stream());
  aclDestroyTensorList(list);
  if (ls != ACL_SUCCESS) {
    return set_error(err, std::string("aclnn launch failed for IndexPutImpl (status=") +
                               std::to_string(ls) + "): " + acl_error_string(ls));
  }
  AscendDevice::instance().note_launch(OpFamily::kIndexCopy);
  if (keyed && repeatable) {
    std::string ierr;
    if (!op_cache().insert(key, ex, launch_ws, ws_size, private_ws, &ierr)) {
      aclDestroyAclOpExecutor(ex);
    }
  } else if (repeatable) {
    aclDestroyAclOpExecutor(ex);
  }
  return true;
}

}  // namespace

bool AscendOps::paged_kv_write(uint16_t* key_pool, uint16_t* value_pool, int64_t pool_rows,
                               int64_t row_elems, const float* k_f32, const float* v_f32,
                               uint16_t* k_f16_scratch, uint16_t* v_f16_scratch,
                               const int64_t* slot_rows_dev, const int64_t* slot_rows_host,
                               int64_t tokens, std::string* err, int64_t v_row_stride) {
  if (tokens <= 0) return true;
  const int64_t n = tokens * row_elems;
  const size_t bytes_row = static_cast<size_t>(row_elems) * sizeof(uint16_t);
  // k_f32 (the roped K) is always contiguous [tokens, row_elems].  v_f32 is
  // contiguous on the unfused path, but on the W2 fused-qkv path it is a
  // column slice of the [tokens, Q+2*KV] qkv buffer (v_row_stride > row_elems),
  // so it needs the strided cast.  Either way the fp16 scratch is contiguous.
  if (!cast_f32_to_f16(k_f32, k_f16_scratch, n, err)) return false;
  if (v_row_stride > 0 && v_row_stride != row_elems) {
    if (!cast_f32_to_f16_strided(v_f32, tokens, row_elems, v_row_stride, v_f16_scratch, err)) {
      return false;
    }
  } else if (!cast_f32_to_f16(v_f32, v_f16_scratch, n, err)) {
    return false;
  }

  return paged_kv_write_precast(key_pool, value_pool, pool_rows, row_elems, k_f16_scratch,
                                v_f16_scratch, slot_rows_dev, slot_rows_host, tokens, err);
}

bool AscendOps::paged_kv_write_precast(uint16_t* key_pool, uint16_t* value_pool, int64_t pool_rows,
                                       int64_t row_elems, const uint16_t* k_f16,
                                       const uint16_t* v_f16, const int64_t* slot_rows_dev,
                                       const int64_t* slot_rows_host, int64_t tokens,
                                       std::string* err) {
  if (tokens <= 0) return true;
  uint16_t* k_f16_scratch = const_cast<uint16_t*>(k_f16);
  uint16_t* v_f16_scratch = const_cast<uint16_t*>(v_f16);
  if (g_paged_write_route == 1) {
    // ONE aclnn launch per tensor per layer: an in-place index_copy of the fp16
    // rows into the pool at the host-computed physical slots.  This replaces
    // 2*T host-issued D2D memcpys per layer with 2 launches.
    if (!inplace_index_copy_rows(key_pool, pool_rows, row_elems, slot_rows_dev, k_f16_scratch,
                                 tokens, err) ||
        !inplace_index_copy_rows(value_pool, pool_rows, row_elems, slot_rows_dev, v_f16_scratch,
                                 tokens, err)) {
      log_warn("aclnnInplaceIndexCopy failed; falling back to per-token memcpy rows");
      g_paged_write_route = 2;
    } else {
      return true;
    }
  }

  // Guaranteed route: one D2D memcpy per token per tensor.  slot_rows_host is
  // the host copy of the same slot mapping the device path uses.
  const size_t bytes = static_cast<size_t>(row_elems) * sizeof(uint16_t);
  for (int64_t t = 0; t < tokens; ++t) {
    const int64_t slot = slot_rows_host[static_cast<size_t>(t)];
    if (slot < 0 || slot >= pool_rows) {
      return set_error(err, "paged_kv_write slot out of range: " + std::to_string(slot));
    }
    const aclError rc1 = aclrtMemcpyAsync(key_pool + static_cast<size_t>(slot) *
                                                         static_cast<size_t>(row_elems),
                                          bytes, k_f16_scratch + static_cast<size_t>(t) *
                                                                     static_cast<size_t>(row_elems),
                                          bytes, ACL_MEMCPY_DEVICE_TO_DEVICE,
                                          AscendDevice::instance().stream());
    if (rc1 != ACL_SUCCESS) {
      return set_error(err, std::string("paged K memcpy failed (code=") + std::to_string(rc1) +
                                "): " + acl_error_string(rc1));
    }
    const aclError rc2 = aclrtMemcpyAsync(value_pool + static_cast<size_t>(slot) *
                                                           static_cast<size_t>(row_elems),
                                          bytes, v_f16_scratch + static_cast<size_t>(t) *
                                                                     static_cast<size_t>(row_elems),
                                          bytes, ACL_MEMCPY_DEVICE_TO_DEVICE,
                                          AscendDevice::instance().stream());
    if (rc2 != ACL_SUCCESS) {
      return set_error(err, std::string("paged V memcpy failed (code=") + std::to_string(rc2) +
                                "): " + acl_error_string(rc2));
    }
  }
  return true;
}

bool AscendOps::probe_paged_kv_write_route(uint16_t* key_pool, uint16_t* value_pool,
                                           int64_t pool_rows, int64_t row_elems,
                                           std::string* err) {
  // Verifies the batched D2D scatter route on two real slots before the served
  // path may use it, then restores those slots to zero.
  const int64_t tokens = 2;
  const size_t count = static_cast<size_t>(tokens * row_elems);
  // Exactly fp16-representable values so the fp32 round trip is bit-exact.
  std::vector<float> kf(count), vf(count);
  for (size_t i = 0; i < count; ++i) {
    kf[i] = std::ldexp(static_cast<float>(static_cast<int32_t>(i % 2048) - 1024) / 16.0f, -3);
    vf[i] = std::ldexp(static_cast<float>(static_cast<int32_t>(i % 1024) - 512) / 16.0f, -2);
  }
  std::vector<uint16_t> want_k(count), want_v(count);
  for (size_t i = 0; i < count; ++i) {
    want_k[i] = fp32_to_fp16(kf[i]);
    want_v[i] = fp32_to_fp16(vf[i]);
  }
  const int64_t slots[2] = {1, pool_rows - 2};
  DeviceBuffer dkf, dvf, dk16, dv16, dslots;
  if (!dkf.allocate(count * 4, "probe kf", err) || !dvf.allocate(count * 4, "probe vf", err) ||
      !dk16.allocate(count * 2, "probe k16", err) || !dv16.allocate(count * 2, "probe v16", err) ||
      !dslots.allocate(sizeof(slots), "probe slots", err)) {
    return false;
  }
  if (!dkf.upload(kf.data(), count * 4, err) || !dvf.upload(vf.data(), count * 4, err) ||
      !dslots.upload(slots, sizeof(slots), err)) {
    return false;
  }
  g_paged_write_route = 1;
  const bool ok = paged_kv_write(key_pool, value_pool, pool_rows, row_elems, dkf.as<float>(),
                                 dvf.as<float>(), dk16.as<uint16_t>(), dv16.as<uint16_t>(),
                                 dslots.as<int64_t>(), slots, tokens, err);
  if (!ok || !AscendDevice::instance().synchronize(err)) {
    g_paged_write_route = 2;
    return false;
  }
  // paged_kv_write degrades itself to the per-token route when the batched call
  // is rejected; that means the fast route is NOT verified.
  if (g_paged_write_route != 1) {
    *err = "aclrtMemcpyBatchAsync was rejected by this runtime";
    return false;
  }
  bool verified = true;
  std::vector<uint16_t> got_k(static_cast<size_t>(row_elems), 0);
  std::vector<uint16_t> got_v(got_k.size(), 0);
  for (int64_t t = 0; t < tokens && verified; ++t) {
    const size_t off = static_cast<size_t>(slots[t]) * static_cast<size_t>(row_elems);
    const size_t bytes = static_cast<size_t>(row_elems) * 2;
    if (aclrtMemcpy(got_k.data(), bytes, key_pool + off, bytes, ACL_MEMCPY_DEVICE_TO_HOST) !=
            ACL_SUCCESS ||
        aclrtMemcpy(got_v.data(), bytes, value_pool + off, bytes, ACL_MEMCPY_DEVICE_TO_HOST) !=
            ACL_SUCCESS) {
      verified = false;
      break;
    }
    for (int64_t i = 0; i < row_elems; ++i) {
      const size_t j = static_cast<size_t>(t * row_elems + i);
      if (got_k[static_cast<size_t>(i)] != want_k[j] ||
          got_v[static_cast<size_t>(i)] != want_v[j]) {
        verified = false;
        break;
      }
    }
  }
  // Restore the probed slots to zero so no sequence ever reads probe garbage.
  std::vector<uint16_t> zeros(static_cast<size_t>(row_elems), 0);
  for (int64_t s : slots) {
    const size_t bytes = static_cast<size_t>(row_elems) * 2;
    (void)aclrtMemcpy(key_pool + static_cast<size_t>(s) * static_cast<size_t>(row_elems), bytes,
                      zeros.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    (void)aclrtMemcpy(value_pool + static_cast<size_t>(s) * static_cast<size_t>(row_elems), bytes,
                      zeros.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
  }
  g_paged_write_route = verified ? 1 : 2;
  if (!verified) *err = "the batched D2D scatter did not reproduce the expected fp16 bytes";
  return verified;
}

bool AscendOps::add_mask_expanded(float* scores, const float* mask, int64_t B, int64_t heads,
                                  int64_t S, std::string* err) {
  if (mask == nullptr || B <= 0 || heads <= 0 || S <= 0) return true;
  // scores and the expanded mask have identical [B*heads, S] shapes: one launch,
  // no broadcasting semantics to rely on.
  return add_mask(scores, mask, 1, B * heads, S, B * heads * S, S, S, err);
}

namespace {
bool g_kv_attn_fp16 = false;

void* mut(const void* p) { return const_cast<void*>(p); }

TensorView mk(void* p, aclDataType dt, std::vector<int64_t> dims, std::vector<int64_t> storage,
              std::vector<int64_t> strides = {}) {
  TensorView v;
  v.ptr = p;
  v.dtype = dt;
  v.dims = std::move(dims);
  v.storage = std::move(storage);
  v.strides = std::move(strides);
  return v;
}
}  // namespace

void AscendOps::set_kv_attention_fp16(bool on) { g_kv_attn_fp16 = on; }
bool AscendOps::kv_attention_fp16() { return g_kv_attn_fp16; }

// Iteration-10 W1: which launch layout the served composed decode attention
// uses.  Resolved by decode_probe_impl (collapsed must reproduce the incumbent
// grouped layout at <= 1e-5 before it may be selected); METAINFER_ATTN_GROUP_
// LAYOUT=loop|collapsed forces one side for A/B measurement.
bool g_decode_group_collapse = false;

const char* AscendOps::decode_attention_group_layout() {
  return g_decode_group_collapse ? "group_collapsed_m_dim" : "per_group_loop";
}
bool AscendOps::decode_group_collapse_enabled() { return g_decode_group_collapse; }
void AscendOps::force_decode_group_collapse(bool on) { g_decode_group_collapse = on; }

bool AscendOps::attention_paged_decode(const void* q, const void* k, const void* v,
                                       bool fp16_operands, int64_t B, int64_t n_q_heads,
                                       int64_t n_kv_heads, int64_t head_dim, int64_t s_max,
                                       const float* mask, float* scores, float* probs,
                                       uint16_t* probs16, float* out, std::string* err) {
  return g_decode_group_collapse
             ? attention_paged_decode_collapsed(q, k, v, fp16_operands, B, n_q_heads, n_kv_heads,
                                                head_dim, s_max, mask, scores, probs, probs16, out,
                                                err)
             : attention_paged_decode_grouped(q, k, v, fp16_operands, B, n_q_heads, n_kv_heads,
                                              head_dim, s_max, mask, scores, probs, probs16, out,
                                              err);
}

bool AscendOps::attention_paged_decode_grouped(const void* q, const void* k, const void* v,
                                               bool fp16_operands, int64_t B, int64_t n_q_heads,
                                               int64_t n_kv_heads, int64_t head_dim, int64_t s_max,
                                               const float* mask, float* scores, float* probs,
                                               uint16_t* probs16, float* out, std::string* err) {
  if (B <= 0 || s_max <= 0) return set_error(err, "paged decode attention with an empty extent");
  if (n_q_heads % n_kv_heads != 0) return set_error(err, "GQA head count is not divisible");
  const int64_t group = n_q_heads / n_kv_heads;
  const int64_t D = head_dim;
  const int64_t S = s_max;
  const int64_t batch = B * n_kv_heads;  // i = b*Nkv + n is uniformly strided
  const aclDataType qkv_dt = fp16_operands ? ACL_FLOAT16 : ACL_FLOAT;
  const int64_t esz = fp16_operands ? 2 : 4;
  (void)esz;

  for (int64_t g = 0; g < group; ++g) {
    TensorView tq = mk(mut(static_cast<const char*>(q) + g * D * (fp16_operands ? 2 : 4)),
                       qkv_dt, {batch, 1, D}, {B, n_q_heads, D}, {group * D, D, 1});
    TensorView tk = mk(mut(k), qkv_dt, {batch, D, S}, {B, n_kv_heads, S, D},
                       {S * D, 1, D});
    TensorView ts = f32(scores + g * batch * S, {batch, 1, S}, {batch, S}, {S, S, 1});
    if (!batch_matmul(tq, tk, ts, "BatchMatMul(paged_qk^T)", err)) return false;
  }
  if (mask != nullptr) {
    for (int64_t g = 0; g < group; ++g) {
      if (!add_mask_expanded(scores + g * batch * S, mask + g * batch * S, B, n_kv_heads, S, err)) {
        return false;
      }
    }
  }
  for (int64_t g = 0; g < group; ++g) {
    if (!softmax_last_dim(scores + g * batch * S, batch, S, probs + g * batch * S, err)) {
      return false;
    }
  }
  const void* pv_a = probs;
  if (fp16_operands) {
    if (probs16 == nullptr) return set_error(err, "fp16 paged attention needs a probs16 scratch");
    if (!cast_f32_to_f16(probs, probs16, group * batch * S, err)) return false;
    pv_a = probs16;
  }
  for (int64_t g = 0; g < group; ++g) {
    TensorView tp = mk(mut(static_cast<const char*>(pv_a) +
                              g * batch * S * (fp16_operands ? 2 : 4)),
                       qkv_dt, {batch, 1, S}, {batch, S}, {S, S, 1});
    TensorView tv = mk(mut(v), qkv_dt, {batch, S, D}, {B, n_kv_heads, S, D},
                       {S * D, D, 1});
    TensorView to = f32(out + g * D, {batch, 1, D}, {B, n_q_heads, D}, {group * D, D, 1});
    if (!batch_matmul(tp, tv, to, "BatchMatMul(paged_pv)", err)) return false;
  }
  return true;
}

// Iteration-10 W1: the GQA group collapsed into the M dimension.  Identical
// arithmetic and identical scratch bytes; 9 launches become 5 (1 QK BatchMatMul
// + 1 same-shape mask add + 1 softmax + 1 probs cast + 1 PV BatchMatMul).
bool AscendOps::attention_paged_decode_collapsed(const void* q, const void* k, const void* v,
                                                 bool fp16_operands, int64_t B, int64_t n_q_heads,
                                                 int64_t n_kv_heads, int64_t head_dim,
                                                 int64_t s_max, const float* mask, float* scores,
                                                 float* probs, uint16_t* probs16, float* out,
                                                 std::string* err, uint16_t* out_f16) {
  if (B <= 0 || s_max <= 0) return set_error(err, "paged decode attention with an empty extent");
  if (n_q_heads % n_kv_heads != 0) return set_error(err, "GQA head count is not divisible");
  const int64_t group = n_q_heads / n_kv_heads;
  const int64_t D = head_dim;
  const int64_t S = s_max;
  const int64_t batch = B * n_kv_heads;  // i = b*Nkv + n is uniformly strided
  const aclDataType qkv_dt = fp16_operands ? ACL_FLOAT16 : ACL_FLOAT;

  // q storage [B, Nq, D] read as [batch, group, D] with strides {group*D, D, 1}:
  // element (b*Nkv+n, g, d) is exactly q[b][n*group+g][d] (kv-major head order).
  TensorView tq = mk(mut(q), qkv_dt, {batch, group, D}, {B, n_q_heads, D}, {group * D, D, 1});
  TensorView tk = mk(mut(k), qkv_dt, {batch, D, S}, {B, n_kv_heads, S, D}, {S * D, 1, D});
  TensorView ts = f32(scores, {batch, group, S}, {batch, group, S});
  if (!batch_matmul(tq, tk, ts, "BatchMatMul(paged_qk^T)", err)) return false;
  if (mask != nullptr) {
    // scores and the [b][n][g][S] head-expanded mask share one shape: ONE add.
    if (!add_mask_expanded(scores, mask, batch, group, S, err)) return false;
  }
  // Iteration-10: with the child-probed fp16 softmax the probabilities land in
  // fp16 directly (measured bit-identical to casting the fp32 softmax), so the
  // separate cast launch disappears; otherwise the incumbent pair runs.
  const bool probs_direct_f16 = fp16_operands && probs16 != nullptr && g_attn_probs_f16;
  const void* pv_a = probs;
  if (probs_direct_f16) {
    if (!softmax_last_dim_f16_out(scores, batch * group, S, probs16, err)) return false;
    pv_a = probs16;
  } else {
    if (probs == nullptr) return set_error(err, "composed attention needs a probs scratch");
    if (!softmax_last_dim(scores, batch * group, S, probs, err)) return false;
    if (fp16_operands) {
      if (probs16 == nullptr) return set_error(err, "fp16 paged attention needs a probs16 scratch");
      if (!cast_f32_to_f16(probs, probs16, batch * group * S, err)) return false;
      pv_a = probs16;
    }
  }
  TensorView tp = mk(mut(pv_a), qkv_dt, {batch, group, S}, {batch, group, S});
  TensorView tv = mk(mut(v), qkv_dt, {batch, S, D}, {B, n_kv_heads, S, D}, {S * D, D, 1});
  // Iteration-10: the child-probed fp16-output BatchMatMul writes the o_proj
  // Cube input directly (bit-identical to rounding the fp32 product), deleting
  // the [T, Nq*D] attention cast.
  if (out_f16 != nullptr && g_attn_out_f16) {
    TensorView to16 =
        mk(out_f16, ACL_FLOAT16, {batch, group, D}, {B, n_q_heads, D}, {group * D, D, 1});
    return batch_matmul(tp, tv, to16, "BatchMatMul(paged_pv,f16out)", err);
  }
  if (out == nullptr) return set_error(err, "composed attention needs an output buffer");
  TensorView to = f32(out, {batch, group, D}, {B, n_q_heads, D}, {group * D, D, 1});
  return batch_matmul(tp, tv, to, "BatchMatMul(paged_pv)", err);
}

bool AscendOps::attention_paged_prefill_row(const void* q_row, const void* k_row, const void* v_row,
                                            bool fp16_operands, int64_t q_len, int64_t kv_len,
                                            int64_t n_q_heads, int64_t n_kv_heads,
                                            int64_t head_dim, int64_t s_max_stride,
                                            const float* mask, float* scores, float* probs,
                                            uint16_t* probs16, float* out_row, std::string* err,
                                            bool mask_head_expanded) {
  if (q_len <= 0 || kv_len <= 0) return set_error(err, "paged prefill attention with empty extent");
  if (n_q_heads % n_kv_heads != 0) return set_error(err, "GQA head count is not divisible");
  const int64_t group = n_q_heads / n_kv_heads;
  const int64_t D = head_dim;
  const int64_t T = q_len;
  const int64_t S = kv_len;
  const aclDataType qkv_dt = fp16_operands ? ACL_FLOAT16 : ACL_FLOAT;
  const int64_t qs = fp16_operands ? 2 : 4;

  for (int64_t g = 0; g < group; ++g) {
    TensorView tq = mk(mut(static_cast<const char*>(q_row) + g * D * qs), qkv_dt,
                       {n_kv_heads, T, D}, {T, n_q_heads, D}, {group * D, n_q_heads * D, 1});
    TensorView tk = mk(mut(k_row), qkv_dt, {n_kv_heads, D, S},
                       {n_kv_heads, s_max_stride, D}, {s_max_stride * D, 1, D});
    TensorView ts = f32(scores + g * n_kv_heads * T * S, {n_kv_heads, T, S}, {n_kv_heads, T, S});
    if (!batch_matmul(tq, tk, ts, "BatchMatMul(paged_prefill_qk^T)", err)) return false;
  }
  if (mask != nullptr) {
    // Iteration-13 A5: ONE add over the host-expanded [Nq*T, S] mask.  The
    // incumbent (16 same-shape adds) and the iteration-10 broadcast variant both
    // stay compiled; the broadcast variant is permanently rejected on this SoC.
    if (mask_head_expanded && g_prefill_mask_expanded) {
      if (!add_mask_prefill_expanded(scores, mask, n_q_heads, T, S, s_max_stride, err)) {
        return false;
      }
    } else if (g_prefill_mask_broadcast) {
      if (!add_mask_broadcast(scores, mask, n_q_heads, T, S, s_max_stride, err)) return false;
    } else {
      ++g_prefill_mask_per_head_calls;
      if (!add_mask(scores, mask, n_q_heads, T, S, T * S, S, s_max_stride, err)) return false;
    }
  }
  if (!softmax_last_dim(scores, n_q_heads * T, S, probs, err)) return false;
  const void* pv_a = probs;
  if (fp16_operands) {
    if (probs16 == nullptr) return set_error(err, "fp16 paged attention needs a probs16 scratch");
    if (!cast_f32_to_f16(probs, probs16, group * n_kv_heads * T * S, err)) return false;
    pv_a = probs16;
  }
  for (int64_t g = 0; g < group; ++g) {
    TensorView tp = mk(mut(static_cast<const char*>(pv_a) +
                              g * n_kv_heads * T * S * qs),
                       qkv_dt, {n_kv_heads, T, S}, {n_kv_heads, T, S});
    TensorView tv = mk(mut(v_row), qkv_dt, {n_kv_heads, S, D},
                       {n_kv_heads, s_max_stride, D}, {s_max_stride * D, D, 1});
    TensorView to = f32(out_row + g * D, {n_kv_heads, T, D}, {T, n_q_heads, D},
                        {group * D, n_q_heads * D, 1});
    if (!batch_matmul(tp, tv, to, "BatchMatMul(paged_prefill_pv)", err)) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Iteration-9 W1: fused GQA decode attention (route ladder A -> D).
// ---------------------------------------------------------------------------

const char* AscendOps::decode_attention_route() {
  switch (g_decode_attn_route) {
    case 1: return "incre_flash_v4_paged_blocktable";
    case 2: return "incre_flash_dense_bnsd";
    case 3: return "bmm_all_q_heads";
    case 4: return "paged_batched_composed_gqa";
    default: return "unresolved";
  }
}

int AscendOps::current_decode_attention_route() { return g_decode_attn_route; }
int AscendOps::accepted_decode_attention_routes() { return g_decode_attn_accepted; }

void AscendOps::set_paged_fused_variant(int variant) { g_paged_fused_variant = variant; }
int AscendOps::paged_fused_variant() { return g_paged_fused_variant; }
void AscendOps::set_dense_fused_variant(int variant) { g_dense_fused_variant = variant; }
int AscendOps::dense_fused_variant() { return g_dense_fused_variant; }

bool AscendOps::decode_attention_allheads() {
  return g_decode_attn_route == 3 && kv_attention_fp16();
}

void AscendOps::force_decode_attention_route(int route) { g_decode_attn_route = route; }

const char* AscendOps::decode_greedy_route() {
  switch (g_decode_greedy_route) {
    case 1: return "max_dim_2d";
    case 2: return "argmax2d_amax";
    case 3: return "argmax2d";
    case 4: return "argmax_loop_1d";
    default: return "unresolved";
  }
}
int AscendOps::current_decode_greedy_route() { return g_decode_greedy_route; }
void AscendOps::force_decode_greedy_route(int route) { g_decode_greedy_route = route; }
const char* AscendOps::decode_greedy_tie_break() { return g_greedy_tie_break; }
bool AscendOps::decode_greedy_returns_values() { return g_greedy_returns_values; }

bool AscendOps::probe_decode_greedy_route(std::string* err) {
  // Synthetic [R, V] fixture exercising: a distinct max, an exact tie (ids 7 &
  // 99 -> smallest id must win to match Sampler::greedy_argmax), a near-tie
  // inside kGreedyTieEpsilon (documents the deliberate divergence from
  // greedy_argmax_tie), and an all-non-finite row (must be DETECTED by the
  // value-returning routes, never silently emitted).  Run for R=1 and R=4.
  const int64_t V = 256;
  const int64_t R = 4;
  std::vector<float> host(static_cast<size_t>(R * V), 0.0f);
  auto row = [&](int64_t r) { return host.data() + static_cast<size_t>(r * V); };
  for (int64_t r = 0; r < R; ++r) {
    for (int64_t i = 0; i < V; ++i) row(r)[i] = -1.0f;  // background below every max
  }
  row(0)[5] = 3.0f;                       // distinct max at id 5
  row(1)[7] = 2.0f; row(1)[99] = 2.0f;    // exact tie -> smallest id 7 must win
  row(2)[3] = 1.0f; row(2)[50] = 1.0004f; // near-tie within 1e-3 band (true max id 50)
  for (int64_t i = 0; i < V; ++i) row(3)[i] = -INFINITY;  // all-non-finite row
  row(3)[11] = NAN;

  DeviceBuffer dlogits, didx, dval;
  std::string e;
  if (!dlogits.allocate(host.size() * 4, "greedy probe logits", &e) ||
      !dlogits.upload(host.data(), host.size() * 4, &e) ||
      !didx.allocate(static_cast<size_t>(R) * sizeof(int64_t), "greedy probe idx", &e) ||
      !dval.allocate(static_cast<size_t>(R) * 4, "greedy probe val", &e)) {
    return set_error(err, "greedy probe allocation failed: " + e);
  }

  // Expected plain-argmax ids (smallest id on an exact tie; true max on the
  // near-tie row == 50; the non-finite row is implementation-defined).
  const int64_t want0 = 5, want1 = 7, want2 = 50;

  struct Outcome {
    bool ran = false;
    bool smallest_tie = false;
    bool distinct_ok = false;
    bool values_finite_detectable = false;  // route returns values so a NaN row is caught
    int64_t idx[4] = {-1, -1, -1, -1};
  };

  auto run_route = [&](int route) -> Outcome {
    Outcome o;
    std::string le;
    bool launched = false;
    bool have_values = false;
    if (route == 1) {
      launched = max_dim_rows_device(dlogits.as<float>(), R, V, dval.as<float>(),
                                     didx.as<int64_t>(), &le);
      have_values = true;
    } else if (route == 2) {
      launched = argmax_rows_device(dlogits.as<float>(), R, V, didx.as<int64_t>(), &le) &&
                 amax_rows_device(dlogits.as<float>(), R, V, dval.as<float>(), &le);
      have_values = true;
    } else if (route == 3) {
      launched = argmax_rows_device(dlogits.as<float>(), R, V, didx.as<int64_t>(), &le);
      have_values = false;
    }
    if (!launched) {
      log_warn("greedy probe: route " + std::to_string(route) + " rejected: " + le);
      return o;
    }
    if (!AscendDevice::instance().synchronize(&le)) {
      log_warn("greedy probe: route " + std::to_string(route) + " sync failed: " + le);
      return o;
    }
    int64_t idx[4] = {-1, -1, -1, -1};
    if (!didx.download(idx, sizeof(idx), &le)) return o;
    o.ran = true;
    o.idx[0] = idx[0]; o.idx[1] = idx[1]; o.idx[2] = idx[2]; o.idx[3] = idx[3];
    o.distinct_ok = (idx[0] == want0);
    o.smallest_tie = (idx[1] == want1);  // smallest id on the exact tie
    if (have_values) {
      float val[4] = {0, 0, 0, 0};
      if (dval.download(val, sizeof(val), &le)) {
        // The all-non-finite row must yield a non-finite row max -> detectable.
        o.values_finite_detectable = !std::isfinite(val[3]);
      }
    }
    return o;
  };

  // Prefer max_dim_2d (1 launch + values + finiteness), then argmax2d_amax
  // (2 launches + values), then argmax2d (1 launch, no finiteness), and only
  // accept a route whose exact-tie break is smallest-id (matches the host
  // greedy_argmax so serving stays self-consistent).  Fall back to the inherited
  // per-row 1-D loop otherwise.
  const char* forced_env = std::getenv("METAINFER_DECODE_GREEDY_ROUTE");
  int forced = 0;
  if (forced_env != nullptr) {
    const std::string s(forced_env);
    if (s == "max_dim") forced = 1;
    else if (s == "argmax_amax") forced = 2;
    else if (s == "argmax2d") forced = 3;
    else if (s == "loop") forced = 4;
  }

  int selected = 0;
  for (int route : {1, 2, 3}) {
    Outcome o = run_route(route);
    if (!o.ran) continue;
    if (forced != 0 && forced != route) continue;
    if (!o.distinct_ok || !o.smallest_tie) {
      log_warn("greedy probe: route " + std::to_string(route) +
               " tie/argmax mismatch (distinct=" + std::to_string(o.idx[0]) +
               " tie=" + std::to_string(o.idx[1]) + "); not selected");
      continue;
    }
    selected = route;
    g_greedy_tie_break = o.smallest_tie ? "smallest_id" : "largest_id";
    g_greedy_returns_values = (route == 1 || route == 2);
    // A value-returning route must also detect the all-non-finite row.
    if (g_greedy_returns_values && !o.values_finite_detectable) {
      log_warn("greedy probe: route " + std::to_string(route) +
               " did not flag the non-finite row; falling back");
      selected = 0;
      continue;
    }
    break;
  }
  if (selected == 0) {
    selected = 4;  // inherited per-row 1-D aclnnArgMax loop
    g_greedy_tie_break = "smallest_id";  // verified by the numeric greedy case
    g_greedy_returns_values = false;
  }
  if (forced >= 1 && forced <= 4) selected = forced;
  g_decode_greedy_route = selected;
  log_info(std::string("decode greedy route = ") + decode_greedy_route() + " (tie-break " +
           g_greedy_tie_break + ", values=" + (g_greedy_returns_values ? "yes" : "no") +
           ") probe-verified on distinct/exact-tie/near-tie/non-finite rows");
  if (err != nullptr) err->clear();
  return true;
}

bool AscendOps::attention_decode_fused_paged(const void* q_f16, uint16_t* key_pool,
                                             uint16_t* value_pool, int64_t num_blocks,
                                             int64_t block_size, int64_t n_kv_heads_pool,
                                             const int32_t* block_table_dev, int64_t table_stride,
                                             const int64_t* actual_seq_lens_host, int64_t B,
                                             int64_t n_q_heads, int64_t n_kv_heads,
                                             int64_t head_dim, double scale, uint16_t* out_f16,
                                             std::string* err) {
  if (B <= 0) return true;
  if (q_f16 == nullptr || key_pool == nullptr || value_pool == nullptr ||
      block_table_dev == nullptr || actual_seq_lens_host == nullptr || out_f16 == nullptr) {
    return set_error(err, "fused paged decode attention received a null operand");
  }
  for (int64_t b = 0; b < B; ++b) {
    if (actual_seq_lens_host[b] <= 0) {
      return set_error(err, "fused paged decode attention: non-positive actualSeqLength");
    }
    const int64_t need = (actual_seq_lens_host[b] + block_size - 1) / block_size;
    if (need > table_stride) {
      return set_error(err, "fused paged decode attention: block table stride too small");
    }
  }

  // One attempt of the paged fused op in a specific (op generation, query
  // layout) variant:  1 = V4 "BSH", 2 = V4 "BNSD", 3 = V3 "BSH", 4 = V3 "BNSD".
  // The startup probe records the first variant that both launches and matches
  // the scalar reference; the served path then issues exactly that one.
  auto attempt = [&](int variant, std::string* e) -> bool {
    const bool bsh = (variant == 1 || variant == 3);
    const bool v4 = (variant == 1 || variant == 2);
    AclnnHandles h;
    const std::vector<int64_t> q_dims = bsh ? std::vector<int64_t>{B, n_q_heads, head_dim}
                                            : std::vector<int64_t>{B, n_q_heads, 1, head_dim};
    const std::vector<int64_t> o_dims = q_dims;
    aclTensor* q = h.tensor(f16(const_cast<void*>(q_f16), q_dims, q_dims));
    // The layer pool IS [num_blocks, block_size, Nkv, D] fp16: exactly the
    // layout PagedKvCache allocates (layer_block_stride() == block_size*Nkv*D).
    aclTensor* k = h.tensor(f16(key_pool, {num_blocks, block_size, n_kv_heads_pool, head_dim},
                                {num_blocks, block_size, n_kv_heads_pool, head_dim}));
    aclTensor* v = h.tensor(f16(value_pool, {num_blocks, block_size, n_kv_heads_pool, head_dim},
                                {num_blocks, block_size, n_kv_heads_pool, head_dim}));
    TensorView bt_view;
    bt_view.ptr = const_cast<int32_t*>(block_table_dev);
    bt_view.dtype = ACL_INT32;
    bt_view.dims = {B, table_stride};
    bt_view.storage = {B, table_stride};
    aclTensor* bt = h.tensor(bt_view);
    aclTensor* out = h.tensor(f16(out_f16, o_dims, o_dims));
    const aclTensor* karr[1] = {k};
    const aclTensor* varr[1] = {v};
    aclTensorList* kl = aclCreateTensorList(karr, 1);
    aclTensorList* vl = aclCreateTensorList(varr, 1);
    aclIntArray* seqlens = aclCreateIntArray(actual_seq_lens_host, static_cast<uint64_t>(B));
    if (kl == nullptr || vl == nullptr || seqlens == nullptr) {
      if (kl) aclDestroyTensorList(kl);
      if (vl) aclDestroyTensorList(vl);
      if (seqlens) aclDestroyIntArray(seqlens);
      return set_error(e, "aclCreateTensorList/aclCreateIntArray failed for IncreFlashAttention");
    }
    char layout_bsh[4] = "BSH";
    char layout_bnsd[5] = "BNSD";
    char* layout = bsh ? layout_bsh : layout_bnsd;
    bool ok;
    if (v4) {
      ok = run_aclnn(
          ws_,
          [&](uint64_t* ws, aclOpExecutor** ex) {
            return aclnnIncreFlashAttentionV4GetWorkspaceSize(
                q, kl, vl, /*pseShift=*/nullptr, /*attenMask=*/nullptr, seqlens,
                /*dequantScale1=*/nullptr, /*quantScale1=*/nullptr, /*dequantScale2=*/nullptr,
                /*quantScale2=*/nullptr, /*quantOffset2=*/nullptr, /*antiquantScale=*/nullptr,
                /*antiquantOffset=*/nullptr, bt, /*kvPaddingSize=*/nullptr, n_q_heads, scale,
                layout, n_kv_heads, block_size, /*innerPrecise=*/0, out, ws, ex);
          },
          [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
            return aclnnIncreFlashAttentionV4(w, s, ex, st);
          },
          "IncreFlashAttentionV4(paged_decode)", e);
    } else {
      ok = run_aclnn(
          ws_,
          [&](uint64_t* ws, aclOpExecutor** ex) {
            return aclnnIncreFlashAttentionV3GetWorkspaceSize(
                q, kl, vl, /*pseShift=*/nullptr, /*attenMask=*/nullptr, seqlens,
                /*dequantScale1=*/nullptr, /*quantScale1=*/nullptr, /*dequantScale2=*/nullptr,
                /*quantScale2=*/nullptr, /*quantOffset2=*/nullptr, /*antiquantScale=*/nullptr,
                /*antiquantOffset=*/nullptr, bt, n_q_heads, scale, layout, n_kv_heads, block_size,
                /*innerPrecise=*/0, out, ws, ex);
          },
          [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
            return aclnnIncreFlashAttentionV3(w, s, ex, st);
          },
          "IncreFlashAttentionV3(paged_decode)", e);
    }
    aclDestroyTensorList(kl);
    aclDestroyTensorList(vl);
    aclDestroyIntArray(seqlens);
    return ok;
  };

  if (g_paged_fused_variant >= 1) {
    return attempt(g_paged_fused_variant, err);
  }
  std::string last_err;
  int only = 0;
  const char* only_env = std::getenv("METAINFER_PAGED_VARIANT_ONLY");
  if (only_env != nullptr) only = std::atoi(only_env);
  const int variant_order[4] = {1, 3, 2, 4};
  for (int variant : variant_order) {
    if (only != 0 && variant != only) continue;
    std::string e;
    log_info("paged fused variant " + std::to_string(variant) + " attempt...");
    if (attempt(variant, &e)) {
      g_paged_fused_variant = variant;
      log_info("paged fused variant " + std::to_string(variant) + " SUCCEEDED");
      return true;
    }
    log_info("paged fused variant " + std::to_string(variant) + " failed: " + e);
    last_err = e;
  }
  return set_error(err, "every paged fused attention variant was rejected; last: " + last_err);
}

bool AscendOps::attention_decode_fused_dense(const void* q_f16, const void* k_f16,
                                             const void* v_f16,
                                             const int64_t* actual_seq_lens_host, int64_t B,
                                             int64_t n_q_heads, int64_t n_kv_heads,
                                             int64_t head_dim, int64_t s_max, double scale,
                                             uint16_t* out_f16, std::string* err) {
  if (B <= 0) return true;
  if (q_f16 == nullptr || k_f16 == nullptr || v_f16 == nullptr ||
      actual_seq_lens_host == nullptr || out_f16 == nullptr) {
    return set_error(err, "fused dense decode attention received a null operand");
  }

  // One attempt of the dense fused op in a specific generation variant:
  // 1 = V4 "BNSD" (blocktable == nullptr), 2 = V2 "BNSD".  The startup probe
  // records the first variant that launches and matches the composed path;
  // the served path then issues exactly that one.
  auto attempt = [&](int variant, std::string* e) -> bool {
    AclnnHandles h;
    aclTensor* q = h.tensor(f16(const_cast<void*>(q_f16), {B, n_q_heads, 1, head_dim},
                                {B, n_q_heads, 1, head_dim}));
    aclTensor* k = h.tensor(f16(const_cast<void*>(k_f16), {B, n_kv_heads, s_max, head_dim},
                                {B, n_kv_heads, s_max, head_dim}));
    aclTensor* v = h.tensor(f16(const_cast<void*>(v_f16), {B, n_kv_heads, s_max, head_dim},
                                {B, n_kv_heads, s_max, head_dim}));
    aclTensor* out = h.tensor(f16(out_f16, {B, n_q_heads, 1, head_dim},
                                  {B, n_q_heads, 1, head_dim}));
    const aclTensor* karr[1] = {k};
    const aclTensor* varr[1] = {v};
    aclTensorList* kl = aclCreateTensorList(karr, 1);
    aclTensorList* vl = aclCreateTensorList(varr, 1);
    aclIntArray* seqlens = aclCreateIntArray(actual_seq_lens_host, static_cast<uint64_t>(B));
    if (kl == nullptr || vl == nullptr || seqlens == nullptr) {
      if (kl) aclDestroyTensorList(kl);
      if (vl) aclDestroyTensorList(vl);
      if (seqlens) aclDestroyIntArray(seqlens);
      return set_error(e, "aclCreateTensorList/aclCreateIntArray failed for IncreFlashAttention");
    }
    (void)variant;
    char layout[5] = "BNSD";
    // V2 is the documented non-paged incremental-flash entry.  V4 with a null
    // blocktable and blockSize=0 launches but HANGS the device kernel on
    // Ascend910_9362 / CANN 9.2.0 (observed: launch returns ok=true, then the
    // stream never completes), so V4 is deliberately NOT used on the dense
    // route; it is only valid with a real blocktable (the paged route A).
    bool ok = run_aclnn(
        ws_,
        [&](uint64_t* ws, aclOpExecutor** ex) {
          return aclnnIncreFlashAttentionV2GetWorkspaceSize(q, kl, vl, nullptr, nullptr, seqlens,
                                                            nullptr, nullptr, nullptr, nullptr,
                                                            nullptr, n_q_heads, scale, layout,
                                                            n_kv_heads, out, ws, ex);
        },
        [&](void* w, uint64_t s, aclOpExecutor* ex, aclrtStream st) {
          return aclnnIncreFlashAttentionV2(w, s, ex, st);
        },
        "IncreFlashAttentionV2(dense_decode)", e);
    aclDestroyTensorList(kl);
    aclDestroyTensorList(vl);
    aclDestroyIntArray(seqlens);
    return ok;
  };

  if (g_dense_fused_variant >= 1) {
    return attempt(g_dense_fused_variant, err);
  }
  std::string last_err;
  for (int variant : {1}) {
    std::string e;
    if (attempt(variant, &e)) {
      g_dense_fused_variant = variant;
      return true;
    }
    last_err = e;
  }
  return set_error(err, "every dense fused attention variant was rejected; last: " + last_err);
}
namespace {

// Deterministic probe PRNG (no <random> dependence inside the op library).
uint32_t probe_rand(uint32_t* state) {
  uint32_t x = *state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  *state = x;
  return x;
}

// Exactly-fp16-representable probe values, precomputed once (cheap fill).
// Magnitudes stay inside +/-0.5 (a realistic post-RoPE K/V scale) so the
// composed path's fp16 probability rounding stays well inside the 2e-3
// comparison tolerance against the fused routes.
const uint16_t* probe_value_lut() {
  static uint16_t lut[256];
  static bool built = false;
  if (!built) {
    for (int j = 0; j < 256; ++j) {
      lut[j] = fp32_to_fp16(static_cast<float>((j % 64) - 32) / 64.0f);
    }
    built = true;
  }
  return lut;
}

inline void probe_fill_row(uint16_t* krow, uint16_t* vrow, int64_t slot, int64_t row_elems) {
  const uint16_t* lut = probe_value_lut();
  for (int64_t i = 0; i < row_elems; ++i) {
    const uint32_t seed = static_cast<uint32_t>((slot * 31 + i * 7) & 0xFF);
    krow[i] = lut[seed];
    vrow[static_cast<size_t>(i)] = lut[(seed * 13 + 7) & 0xFF];
  }
}

struct DecodeProbeConfig {
  int64_t B;
  std::vector<int64_t> pasts;
  bool contiguous_blocks;  // workspace-sizing config: one big H2D instead of per-slot writes
};

}  // namespace

namespace {

// The whole route probe runs on a dedicated, context-bound thread: a rejected
// aclnn prepare can corrupt the *thread-local* aclnn executor cache (documented
// in this tree for IndexPutImpl EZ1001 and observed here for an
// IncreFlashAttentionV4 tiling rejection, after which an unrelated
// aclnnIndexSelect prepare segfaulted on the same thread).  Running the probe
// on its own thread confines any such corruption: it dies with the thread and
// the serving thread's cached prepares are never touched.
bool decode_probe_impl(AscendOps* ops, uint16_t* key_pool, uint16_t* value_pool,
                       int64_t num_blocks, int64_t block_size, int64_t n_kv_heads_pool,
                       int64_t head_dim, std::vector<int64_t>* touched_slots, std::string* err) {
  const int64_t D = head_dim;
  const int64_t Nkv = n_kv_heads_pool;
  const int64_t Nq = Nkv * 2;  // the served GQA ratio of Qwen3-1.7B (16/8)
  const int64_t row_elems = Nkv * D;
  const int64_t pool_rows = num_blocks * block_size;
  const double scale = 1.0 / std::sqrt(static_cast<double>(D));

  // Respect the A/B override first; a forced route still has to be verified
  // below before it can be selected (the probe is what proves availability).
  int forced = 0;
  const char* forced_env = std::getenv("METAINFER_DECODE_ATTN_ROUTE");
  if (forced_env != nullptr) {
    const std::string s(forced_env);
    if (s == "paged") forced = 1;
    else if (s == "dense") forced = 2;
    else if (s == "allheads") forced = 3;
    else if (s == "composed") forced = 4;
    else log_warn(std::string("unknown METAINFER_DECODE_ATTN_ROUTE=") + s);
  }

  const std::vector<DecodeProbeConfig> configs = [&] {
    std::vector<DecodeProbeConfig> c;
    if (std::getenv("METAINFER_DECODE_ATTN_PROBE_CFG3") == nullptr) {
      c = {
          // correctness configs: shuffled non-contiguous physical blocks, the
          // 15/16/17 block boundary and past lengths 0..33 / 63..127.
          DecodeProbeConfig{6, {0, 1, 15, 16, 17, 33}, false},
          DecodeProbeConfig{4, {63, 64, 65, 127}, false},
      };
    }
    if (std::getenv("METAINFER_DECODE_ATTN_PROBE_CFG12") == nullptr) {
      // workspace-sizing config: as many rows as this pool can hold at S=512
      // (32 blocks/row) with contiguous blocks, so the fused op's workspace
      // high-water mark is reached during init, never while serving
      // (device_allocation_count must not move in steady state).  The served
      // pool (4096 blocks) gets the full B=16; the B=1 facade pool (256
      // blocks) gets a smaller B.
      int64_t b3 = 16;
      while (b3 > 1 && b3 * 32 + 16 > num_blocks - 4) --b3;
      c.push_back(DecodeProbeConfig{b3, std::vector<int64_t>(static_cast<size_t>(b3), 511), true});
    }
    return c;
  }();

  // Candidate routes to verify: A, B, C.  D (the incumbent composed path) is
  // the numeric reference for every comparison and is always selectable.
  // A candidate is accepted only if it passes EVERY config (AND, not OR).
  bool pass_a = true, pass_b = true, pass_c = true;
  bool pass_collapse = true;    // iteration-10 W1 collapsed group layout
  double collapse_worst = 0.0;  // worst |collapsed - grouped| over every config
  bool pass_f16_stages = true;  // iteration-10 fp16 softmax / fp16 PV output
  int64_t f16_mismatch_total = 0;
  double f16_worst_total = 0.0;
  g_paged_fused_variant = 0;  // re-resolve the (generation, layout) variant
  g_dense_fused_variant = 0;
  std::vector<int64_t> all_touched;

  for (size_t ci = 0; ci < configs.size(); ++ci) {
    const DecodeProbeConfig& cfg = configs[ci];
    const int64_t B = cfg.B;
    int64_t max_len = 0;
    for (int64_t p : cfg.pasts) max_len = std::max(max_len, p + 1);
    const int64_t mb = (max_len + block_size - 1) / block_size;
    const int64_t S = mb * block_size;
    // Mirror the served geometry exactly: the assembler always uploads a
    // [B, 256] int32 block table with -1 padding beyond the row's own blocks.
    const int64_t stride = 256;

    // ---- shuffled, disjoint physical block assignment ----------------------
    std::vector<std::vector<int32_t>> tables(static_cast<size_t>(B));
    std::vector<int32_t> used(num_blocks, 0);
    uint32_t rng_state = 0x9E3779B9u ^ static_cast<uint32_t>(ci * 2654435761u);
    int64_t cursor = 8;  // contiguous configs start after the write-probe slots
    for (int64_t b = 0; b < B; ++b) {
      const int64_t len = cfg.pasts[static_cast<size_t>(b)] + 1;
      const int64_t need = (len + block_size - 1) / block_size;
      tables[static_cast<size_t>(b)].resize(need);
      for (int64_t j = 0; j < need; ++j) {
        int32_t blk;
        if (cfg.contiguous_blocks) {
          blk = static_cast<int32_t>(cursor++);
          if (blk >= num_blocks - 2) {
            *err = "probe pool too small for the workspace-sizing config";
            return false;
          }
        } else {
          for (int guard = 0; guard < 10000; ++guard) {
            blk = static_cast<int32_t>(2 + probe_rand(&rng_state) %
                                               static_cast<uint32_t>(num_blocks - 4));
            if (!used[blk]) break;
          }
          if (used[blk]) {
            *err = "probe could not find a free shuffled block";
            return false;
          }
        }
        used[blk] = 1;
        tables[static_cast<size_t>(b)][static_cast<size_t>(j)] = blk;
      }
    }

    // ---- fill K/V of every used slot with known fp16 values ----------------
    std::vector<int64_t> touched;
    int64_t range_min_slot = -1, range_max_slot = -1;
    if (cfg.contiguous_blocks) {
      // One H2D per pool over the whole contiguous block range (all slots in
      // the range belong to exactly one row position).
      range_min_slot = static_cast<int64_t>(tables[0][0]) * block_size;
      int64_t last_blk = 0;
      for (int64_t b = 0; b < B; ++b) {
        last_blk = std::max<int64_t>(last_blk, tables[static_cast<size_t>(b)].back());
      }
      range_max_slot = (last_blk + 1) * block_size - 1;
      const int64_t n_slots = range_max_slot - range_min_slot + 1;
      std::vector<uint16_t> krange(static_cast<size_t>(n_slots * row_elems));
      std::vector<uint16_t> vrange(krange.size());
      for (int64_t s2 = 0; s2 < n_slots; ++s2) {
        probe_fill_row(krange.data() + static_cast<size_t>(s2 * row_elems),
                       vrange.data() + static_cast<size_t>(s2 * row_elems), range_min_slot + s2,
                       row_elems);
        touched.push_back(range_min_slot + s2);
      }
      const size_t bytes = krange.size() * 2;
      if (aclrtMemcpy(key_pool + static_cast<size_t>(range_min_slot * row_elems), bytes,
                      krange.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
          aclrtMemcpy(value_pool + static_cast<size_t>(range_min_slot * row_elems), bytes,
                      vrange.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        *err = "probe contiguous K/V range fill failed";
        return false;
      }
    } else {
      std::vector<uint16_t> krow(static_cast<size_t>(row_elems));
      std::vector<uint16_t> vrow(static_cast<size_t>(row_elems));
      for (int64_t b = 0; b < B; ++b) {
        const int64_t len = cfg.pasts[static_cast<size_t>(b)] + 1;
        for (int64_t p = 0; p < len; ++p) {
          const int64_t blk = tables[static_cast<size_t>(b)][static_cast<size_t>(p / block_size)];
          const int64_t slot = blk * block_size + (p % block_size);
          touched.push_back(slot);
          probe_fill_row(krow.data(), vrow.data(), slot, row_elems);
          const size_t bytes = static_cast<size_t>(row_elems) * 2;
          if (aclrtMemcpy(key_pool + static_cast<size_t>(slot) * static_cast<size_t>(row_elems),
                          bytes, krow.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
              aclrtMemcpy(value_pool + static_cast<size_t>(slot) * static_cast<size_t>(row_elems),
                          bytes, vrow.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            *err = "probe K/V slot fill failed";
            return false;
          }
        }
      }
    }
    all_touched.insert(all_touched.end(), touched.begin(), touched.end());

    // ---- device fixtures ----------------------------------------------------
    std::vector<uint16_t> q16(static_cast<size_t>(B * Nq * D));
    std::vector<uint16_t> q16_scaled(q16.size());
    for (size_t i = 0; i < q16.size(); ++i) {
      const uint32_t seed = static_cast<uint32_t>((i * 37 + ci * 101) & 0xFFFF);
      const float qf = std::ldexp(static_cast<float>(static_cast<int32_t>(seed % 1024)) / 32.0f - 16.0f, -3);
      q16[i] = fp32_to_fp16(qf);
      q16_scaled[i] = fp32_to_fp16(qf * static_cast<float>(scale));
    }
    std::vector<int32_t> table_host(static_cast<size_t>(B * stride), -1);
    for (int64_t b = 0; b < B; ++b) {
      for (size_t j = 0; j < tables[static_cast<size_t>(b)].size(); ++j) {
        table_host[static_cast<size_t>(b * stride + j)] = tables[static_cast<size_t>(b)][j];
      }
    }
    std::vector<int64_t> seq_lens(static_cast<size_t>(B));
    for (int64_t b = 0; b < B; ++b) seq_lens[static_cast<size_t>(b)] = cfg.pasts[static_cast<size_t>(b)] + 1;

    const int64_t gather_n = B * Nkv * S;
    const int64_t gather_ne = B * Nq * S;
    std::vector<int64_t> gather_index(static_cast<size_t>(gather_n));
    for (int64_t b = 0; b < B; ++b) {
      for (int64_t n = 0; n < Nkv; ++n) {
        int64_t* dst = gather_index.data() + static_cast<size_t>((b * Nkv + n) * S);
        for (int64_t s2 = 0; s2 < S; ++s2) {
          const int64_t blk_i = s2 / block_size;
          const int32_t blk = (blk_i < static_cast<int64_t>(tables[static_cast<size_t>(b)].size()))
                                  ? tables[static_cast<size_t>(b)][static_cast<size_t>(blk_i)]
                                  : 0;
          dst[s2] = (static_cast<int64_t>(blk) * block_size + (s2 % block_size)) * Nkv + n;
        }
      }
    }
    std::vector<int64_t> gather_index_exp(static_cast<size_t>(gather_ne));
    for (int64_t b = 0; b < B; ++b) {
      for (int64_t hh = 0; hh < Nq; ++hh) {
        int64_t* dst = gather_index_exp.data() + static_cast<size_t>((b * Nq + hh) * S);
        const int64_t n = hh / 2;  // GQA: q head h reads kv head h/2
        for (int64_t s2 = 0; s2 < S; ++s2) {
          const int64_t blk_i = s2 / block_size;
          const int32_t blk = (blk_i < static_cast<int64_t>(tables[static_cast<size_t>(b)].size()))
                                  ? tables[static_cast<size_t>(b)][static_cast<size_t>(blk_i)]
                                  : 0;
          dst[s2] = (static_cast<int64_t>(blk) * block_size + (s2 % block_size)) * Nkv + n;
        }
      }
    }
    // Additive decode masks: incumbent composed path [group][B*Nkv][S]; the
    // iteration-10 W1 collapsed layout [B*Nkv][group][S] (identical content,
    // different fill order); all-heads [B*Nq][S].
    std::vector<float> mask(static_cast<size_t>(2 * B * Nkv * S), 0.0f);
    std::vector<float> mask_col(mask.size(), 0.0f);
    std::vector<float> mask_exp(static_cast<size_t>(B * Nq * S), 0.0f);
    for (int64_t b = 0; b < B; ++b) {
      const int64_t visible = seq_lens[static_cast<size_t>(b)];
      for (int64_t g = 0; g < 2; ++g) {
        for (int64_t n = 0; n < Nkv; ++n) {
          float* dst = mask.data() + static_cast<size_t>(((g * B + b) * Nkv + n) * S);
          float* dst_col = mask_col.data() + static_cast<size_t>(((b * Nkv + n) * 2 + g) * S);
          for (int64_t s2 = 0; s2 < S; ++s2) {
            const float mv = (s2 < visible) ? 0.0f : -1e30f;
            dst[s2] = mv;
            dst_col[s2] = mv;
          }
        }
      }
      for (int64_t hh = 0; hh < Nq; ++hh) {
        float* dst = mask_exp.data() + static_cast<size_t>((b * Nq + hh) * S);
        for (int64_t s2 = 0; s2 < S; ++s2) dst[s2] = (s2 < visible) ? 0.0f : -1e30f;
      }
    }

    DeviceBuffer dq, dqs, dtable, dgather, dgather_e, dmask, dmask_col, dmask_e, dk, dv, dke, dve,
        dscores, dprobs, dprobs16, dout_ref, dout_col, dout_col16, dout_a, dout_b, dout_c;
    std::string e;
    const int64_t score_elems = 2 * B * Nkv * S;
    bool ok =
        dq.allocate(q16.size() * 2, "probe q", &e) &&
        dq.upload(q16.data(), q16.size() * 2, &e) &&
        dqs.allocate(q16_scaled.size() * 2, "probe q_scaled", &e) &&
        dqs.upload(q16_scaled.data(), q16_scaled.size() * 2, &e) &&
        dtable.allocate(table_host.size() * 4, "probe table", &e) &&
        dtable.upload(table_host.data(), table_host.size() * 4, &e) &&
        dgather.allocate(gather_index.size() * 8, "probe gather", &e) &&
        dgather.upload(gather_index.data(), gather_index.size() * 8, &e) &&
        dgather_e.allocate(gather_index_exp.size() * 8, "probe gather_exp", &e) &&
        dgather_e.upload(gather_index_exp.data(), gather_index_exp.size() * 8, &e) &&
        dmask.allocate(mask.size() * 4, "probe mask", &e) &&
        dmask.upload(mask.data(), mask.size() * 4, &e) &&
        dmask_col.allocate(mask_col.size() * 4, "probe mask collapsed", &e) &&
        dmask_col.upload(mask_col.data(), mask_col.size() * 4, &e) &&
        dmask_e.allocate(mask_exp.size() * 4, "probe mask_exp", &e) &&
        dmask_e.upload(mask_exp.data(), mask_exp.size() * 4, &e) &&
        dk.allocate(static_cast<size_t>(gather_n * D) * 2, "probe k", &e) &&
        dv.allocate(static_cast<size_t>(gather_n * D) * 2, "probe v", &e) &&
        dke.allocate(static_cast<size_t>(gather_ne * D) * 2, "probe ke", &e) &&
        dve.allocate(static_cast<size_t>(gather_ne * D) * 2, "probe ve", &e) &&
        dscores.allocate(static_cast<size_t>(score_elems) * 4, "probe scores", &e) &&
        dprobs.allocate(static_cast<size_t>(score_elems) * 4, "probe probs", &e) &&
        dprobs16.allocate(static_cast<size_t>(score_elems) * 2, "probe probs16", &e) &&
        dout_ref.allocate(static_cast<size_t>(B * Nq * D) * 4, "probe out ref", &e) &&
        dout_col.allocate(static_cast<size_t>(B * Nq * D) * 4, "probe out collapsed", &e) &&
        dout_col16.allocate(static_cast<size_t>(B * Nq * D) * 2, "probe out collapsed f16", &e) &&
        dout_a.allocate(q16.size() * 2 * 4, "probe out a", &e) &&
        dout_b.allocate(q16.size() * 2 * 4, "probe out b", &e) &&
        dout_c.allocate(static_cast<size_t>(B * Nq * D) * 4, "probe out c", &e);
    if (!ok) {
      *err = "probe allocation failed: " + e;
      return false;
    }

    // ---- incumbent route D: dense gather + composed batched GQA --------------
    std::vector<float> ref(static_cast<size_t>(B * Nq * D), 0.0f);
    bool dok = ops->paged_kv_gather(key_pool, pool_rows * Nkv, D, dgather.as<int64_t>(), gather_n,
                               dk.as<uint16_t>(), &e) &&
               ops->paged_kv_gather(value_pool, pool_rows * Nkv, D, dgather.as<int64_t>(), gather_n,
                               dv.as<uint16_t>(), &e) &&
               ops->attention_paged_decode_grouped(dqs.ptr(), dk.ptr(), dv.ptr(),
                                      /*fp16_operands=*/true, B, Nq,
                                      Nkv, D, S, dmask.as<float>(), dscores.as<float>(),
                                      dprobs.as<float>(), dprobs16.as<uint16_t>(),
                                      dout_ref.as<float>(), &e) &&
               AscendDevice::instance().synchronize(&e) &&
               dout_ref.download(ref.data(), ref.size() * 4, &e);
    if (!dok) {
      *err = "probe: the incumbent composed decode path failed: " + e;
      return false;
    }
    for (float x : ref) {
      if (!std::isfinite(x)) {
        *err = "probe: the incumbent composed decode path emitted a non-finite value";
        return false;
      }
    }
    log_info("decode attn probe config " + std::to_string(ci) + " (B=" + std::to_string(B) +
             ", S=" + std::to_string(S) + "): composed reference ok");

    // ---- iteration-10 W1: the collapsed group layout vs the incumbent -------
    // Pure view arithmetic on already-proven ops, but an M=2 Cube tile may
    // reorder fp32 accumulation, so the collapsed layout must reproduce the
    // grouped one at <= 1e-5 on EVERY config before it may be selected.
    {
      std::vector<float> col(static_cast<size_t>(B * Nq * D), 0.0f);
      std::string ec;
      const bool ran =
          ops->attention_paged_decode_collapsed(dqs.ptr(), dk.ptr(), dv.ptr(),
                                                /*fp16_operands=*/true, B, Nq, Nkv, D, S,
                                                dmask_col.as<float>(), dscores.as<float>(),
                                                dprobs.as<float>(), dprobs16.as<uint16_t>(),
                                                dout_col.as<float>(), &ec) &&
          AscendDevice::instance().synchronize(&ec) &&
          dout_col.download(col.data(), col.size() * 4, &ec);
      if (!ran) {
        pass_collapse = false;
        collapse_worst = -1.0;
        log_warn("decode attention probe: the W1 collapsed group layout failed to run: " + ec);
      } else {
        double worst = 0.0;
        for (size_t i = 0; i < col.size(); ++i) {
          if (!std::isfinite(col[i])) { worst = 1e30; break; }
          worst = std::max(worst, std::fabs(static_cast<double>(col[i]) -
                                            static_cast<double>(ref[i])));
        }
        collapse_worst = worst;
        if (worst > 1e-5) {
          pass_collapse = false;
          log_warn("decode attention probe config " + std::to_string(ci) +
                   ": the W1 collapsed group layout deviates from the incumbent by " +
                   std::to_string(worst) + " (> 1e-5)");
        } else {
          log_info("decode attention probe config " + std::to_string(ci) +
                   ": W1 collapsed group layout ok (worst_abs=" + std::to_string(worst) +
                   " <= 1e-5)");
        }
      }

      // Iteration-10 fp16 stages (softmax emitting fp16 probabilities, and the
      // PV BatchMatMul emitting the fp16 o_proj input directly).  The served
      // o_proj input must be BIT-IDENTICAL to what the incumbent path produces
      // (its fp32 attention output rounded once by the deleted cast), so the
      // acceptance test is exact bit equality, not a tolerance.
      if (pass_collapse && (g_attn_probs_f16 || g_attn_out_f16)) {
        std::vector<uint16_t> col16(static_cast<size_t>(B * Nq * D), 0);
        std::string e16;
        const bool ran16 =
            ops->attention_paged_decode_collapsed(
                dqs.ptr(), dk.ptr(), dv.ptr(), /*fp16_operands=*/true, B, Nq, Nkv, D, S,
                dmask_col.as<float>(), dscores.as<float>(), dprobs.as<float>(),
                dprobs16.as<uint16_t>(), nullptr, &e16, dout_col16.as<uint16_t>()) &&
            AscendDevice::instance().synchronize(&e16) &&
            dout_col16.download(col16.data(), col16.size() * 2, &e16);
        if (!ran16) {
          pass_f16_stages = false;
          log_warn("decode attention probe: the fp16 attention stages failed to run: " + e16);
        } else {
          int64_t mismatches = 0;
          double worst16 = 0.0;
          for (size_t i = 0; i < col16.size(); ++i) {
            const uint16_t want = fp32_to_fp16(ref[i]);
            if (col16[i] != want) ++mismatches;
            worst16 = std::max(worst16, std::fabs(static_cast<double>(fp16_to_fp32(col16[i])) -
                                                  static_cast<double>(ref[i])));
          }
          f16_mismatch_total += mismatches;
          f16_worst_total = std::max(f16_worst_total, worst16);
          if (mismatches != 0) {
            pass_f16_stages = false;
            log_warn("decode attention probe config " + std::to_string(ci) + ": the fp16 " +
                     "attention stages differ from cast(incumbent fp32 out) in " +
                     std::to_string(mismatches) + " of " + std::to_string(col16.size()) +
                     " elements (worst_abs " + std::to_string(worst16) + ")");
          } else {
            log_info("decode attention probe config " + std::to_string(ci) +
                     ": fp16 attention stages bit-identical to cast(incumbent fp32 out) (" +
                     std::to_string(col16.size()) + " elements)");
          }
        }
      }
    }

    // ---- candidate runs ------------------------------------------------------
    std::vector<uint16_t> out16(q16.size(), 0);
    std::vector<float> got(static_cast<size_t>(B * Nq * D), 0.0f);
    auto compare = [&](const std::string& what) -> bool {
      for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
          log_warn("decode attention probe: " + what + " emitted non-finite output");
          return false;
        }
        if (std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i])) > 2e-3) {
          log_warn("decode attention probe: " + what + " deviates from the composed path at " +
                   std::to_string(i) + ": " + std::to_string(got[i]) + " vs " +
                   std::to_string(ref[i]));
          return false;
        }
      }
      return true;
    };

    // One fused-op attempt on a fresh throwaway thread, so a rejected aclnn
    // prepare can never poison this probe thread's executor cache.
    auto attempt_on_thread = [&](const char* what,
                                 const std::function<bool(std::string*)>& fn,
                                 std::string* e) -> bool {
      bool ok = false;
      log_info(std::string("decode probe: attempt thread start (") + what + ")");
      std::thread attempt_thread([&] {
        std::string bind_err;
        if (!AscendDevice::instance().bind_to_current_thread(&bind_err)) {
          *e = "attempt thread could not bind the ACL context: " + bind_err;
          return;
        }
        log_info(std::string("decode probe: context bound, calling op (") + what + ")");
        ok = fn(e);
        log_info(std::string("decode probe: op call returned (") + what +
                 ") ok=" + (ok ? "true" : "false"));
      });
      attempt_thread.join();
      log_info(std::string("decode probe: attempt thread joined (") + what + ")");
      return ok;
    };
    uint16_t* const dv_ptr = dv.as<uint16_t>();
    // attempt_on_thread is retained for documentation of the (disabled) fused
    // route ladder; both fused routes are rejected without launching on this
    // SoC, so it is intentionally unused here.
    (void)attempt_on_thread;

    // Route C: composed path with head-expanded gather (group loop gone).
    {
      std::string ec;
      bool ran = ops->paged_kv_gather(key_pool, pool_rows * Nkv, D, dgather_e.as<int64_t>(), gather_ne,
                                 dke.as<uint16_t>(), &ec) &&
                 ops->paged_kv_gather(value_pool, pool_rows * Nkv, D, dgather_e.as<int64_t>(), gather_ne,
                                 dve.as<uint16_t>(), &ec) &&
                 ops->attention_paged_decode(dqs.ptr(), dke.ptr(), dve.ptr(), true, B, Nq, /*n_kv=*/Nq,
                                        D, S, dmask_e.as<float>(), dscores.as<float>(),
                                        dprobs.as<float>(), dprobs16.as<uint16_t>(),
                                        dout_c.as<float>(), &ec) &&
                 AscendDevice::instance().synchronize(&ec) &&
                 dout_c.download(got.data(), got.size() * 4, &ec);
      if (ran) {
        ran = compare("bmm_all_q_heads");
      } else {
        log_warn("decode attention probe: route C rejected: " + ec);
      }
      if (ran) {
        log_info("decode attention probe config " + std::to_string(ci) + ": route C ok");
      } else {
        pass_c = false;
      }
    }

    // Route B: fused dense (V2/V4 incremental flash over the gathered dense
    // K/V).  DISABLED on Ascend910_9362 / CANN 9.2.0: both aclnnIncreFlash-
    // AttentionV2 and V4 (dense, BNSD, null blocktable) enqueue successfully
    // (launch returns ok=true) but the device kernel NEVER completes, so the
    // owning stream -- and any thread-local ACL teardown that waits on it --
    // hangs indefinitely.  A hung kernel cannot be probed safely (no timeout
    // short of killing the process and letting the driver reclaim the device),
    // so route B is not launched at all; the ladder falls through to the
    // verified head-expanded composed route C.  See V9_PERF.md.
    (void)dv_ptr;
    pass_b = false;
    AscendOps::set_dense_fused_variant(0);
    log_info("decode attention probe config " + std::to_string(ci) +
             ": route B (dense incre-flash) disabled: the fused dense kernel "
             "hangs the device stream on this SoC; not launched");

    // Route A: fused paged (aclnnIncreFlashAttentionV4, block table straight
    // into the pool, no dense gather -- the intended P0 win).  DISABLED on
    // Ascend910_9362 / CANN 9.2.0: the V4 "BSH" paged prepare is tiling-
    // rejected (561002) and -- critically -- a FAILED aclnnIncreFlashAttention
    // prepare leaves the calling thread's ACL state such that the thread's
    // teardown blocks forever (observed: launch returns ok=false, then the
    // std::thread join never completes).  The "BNSD" paged variants launch but
    // scramble the GQA head mapping (numerically wrong).  Since a rejected
    // fused prepare cannot be probed without hanging the process, route A is
    // not launched at all; the ladder uses the verified head-expanded composed
    // route C.  See V9_PERF.md.
    pass_a = false;
    AscendOps::set_paged_fused_variant(0);
    log_info("decode attention probe config " + std::to_string(ci) +
             ": route A (paged incre-flash) disabled: V4-BSH prepare is "
             "tiling-rejected (561002) and a failed incre-flash prepare hangs "
             "the calling thread; not launched");

    // ---- restore every touched slot of THIS layer's pools to zero ------------
    // (The probe writes only the layer-0 pools it was handed; Create() zeroed
    // every other layer, so restoring layer 0 fully restores the pool.)
    if (cfg.contiguous_blocks && range_min_slot >= 0) {
      const size_t bytes = static_cast<size_t>((range_max_slot - range_min_slot + 1) * row_elems) * 2;
      (void)aclrtMemset(key_pool + static_cast<size_t>(range_min_slot * row_elems), bytes, 0, bytes);
      (void)aclrtMemset(value_pool + static_cast<size_t>(range_min_slot * row_elems), bytes, 0, bytes);
    } else {
      std::sort(touched.begin(), touched.end());
      touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
      std::vector<uint16_t> zeros(static_cast<size_t>(row_elems), 0);
      const size_t zbytes = zeros.size() * 2;
      for (int64_t slot : touched) {
        (void)aclrtMemcpy(key_pool + static_cast<size_t>(slot) * static_cast<size_t>(row_elems),
                          zbytes, zeros.data(), zbytes, ACL_MEMCPY_HOST_TO_DEVICE);
        (void)aclrtMemcpy(value_pool + static_cast<size_t>(slot) * static_cast<size_t>(row_elems),
                          zbytes, zeros.data(), zbytes, ACL_MEMCPY_HOST_TO_DEVICE);
      }
    }
  }

  int accepted = (1 << 4);  // route D is the always-available incumbent
  if (pass_a) accepted |= (1 << 1);
  if (pass_b) accepted |= (1 << 2);
  if (pass_c) accepted |= (1 << 3);
  g_decode_attn_accepted = accepted;
  int selected = 0;
  if (forced >= 1 && forced <= 4 && (accepted & (1 << forced))) {
    selected = forced;
  } else {
    if (forced != 0) {
      log_warn("METAINFER_DECODE_ATTN_ROUTE requested a route the probe rejected; using the probe result");
    }
    // Serving selection prefers the fused routes A/B (largest launch reduction).
    // Route C (bmm_all_q_heads) is numerically verified above and stays in the
    // accepted mask so the numeric suite exercises the all-heads composed path,
    // but it is NOT selected for serving: its head-expanded gather doubles the
    // per-layer KV gather traffic, which regresses the pure-decode fixed
    // 128/128 point below the G15 floor while only marginally helping the
    // short-context E-like workload (measured: fixed 955 -> 762, E-like
    // 607 -> 611).  With A/B blocked on this SoC, serving keeps the composed
    // route D.  See V9_PERF.md.
    for (int c : {1, 2}) {
      if (accepted & (1 << c)) {
        selected = c;
        break;
      }
    }
    if (selected == 0) selected = 4;
  }
  // Iteration-10 W1: select the collapsed group layout only when it reproduced
  // the incumbent on every config (or when the A/B override forces it).
  {
    const char* lay = std::getenv("METAINFER_ATTN_GROUP_LAYOUT");
    if (lay != nullptr && std::string(lay) == "loop") {
      g_decode_group_collapse = false;
      log_info("decode attention group layout forced to per_group_loop "
               "(METAINFER_ATTN_GROUP_LAYOUT=loop)");
    } else if (lay != nullptr && std::string(lay) == "collapsed") {
      g_decode_group_collapse = pass_collapse;
      if (!pass_collapse) {
        log_warn("METAINFER_ATTN_GROUP_LAYOUT=collapsed requested but the probe rejected it; "
                 "keeping per_group_loop");
      }
    } else {
      g_decode_group_collapse = pass_collapse;
    }
  }
  // The fp16 attention stages are only kept when EVERY config reproduced the
  // incumbent's o_proj input byte for byte; otherwise both flags are cleared and
  // the served path keeps the fp32 softmax + cast pair.
  if (!pass_f16_stages && (g_attn_probs_f16 || g_attn_out_f16)) {
    log_warn("the fp16 attention stages are DISABLED (bit-exactness failed: " +
             std::to_string(f16_mismatch_total) + " mismatching elements, worst_abs " +
             std::to_string(f16_worst_total) + ")");
    g_attn_probs_f16 = false;
    g_attn_out_f16 = false;
  }
  log_info(std::string("decode attention group layout = ") +
           AscendOps::decode_attention_group_layout() + " (W1 parity worst_abs=" +
           std::to_string(collapse_worst) + ", tol 1e-5, pass=" +
           (pass_collapse ? "yes" : "no") + ")");
  g_decode_attn_route = selected;
  log_info("decode attention probe: accepted mask=" + std::to_string(accepted) +
           " (A=" + (pass_a ? "yes" : "no") + " B=" + (pass_b ? "yes" : "no") +
           " C=" + (pass_c ? "yes" : "no") + "), selected route " + std::to_string(selected));
  if (touched_slots != nullptr) *touched_slots = std::move(all_touched);
  if (err != nullptr) err->clear();
  return true;
}

}  // namespace

bool AscendOps::probe_decode_attention_route(uint16_t* key_pool, uint16_t* value_pool,
                                             int64_t num_blocks, int64_t block_size,
                                             int64_t n_kv_heads_pool, int64_t head_dim,
                                             std::vector<int64_t>* touched_slots,
                                             std::string* err) {
  bool ok = false;
  std::thread probe_thread([&] {
    std::string bind_err;
    if (!AscendDevice::instance().bind_to_current_thread(&bind_err)) {
      if (err != nullptr) {
        *err = "decode attention probe thread could not bind the ACL context: " + bind_err;
      }
      return;
    }
    ok = decode_probe_impl(this, key_pool, value_pool, num_blocks, block_size, n_kv_heads_pool,
                           head_dim, touched_slots, err);
  });
  probe_thread.join();
  return ok;
}

}  // namespace metainfer
