#pragma once

#include <cstdint>
#include <string>

#include "metainfer/ascend_device.hpp"

namespace metainfer {

// Semantic operator library on top of the verified aclnn primitives.
//
// Conventions (see plan.md §8):
//   * activations are FP32 on device unless stated otherwise;
//   * matrix weights are FP16, row-major logical [N, K];
//   * linear is Y[M,N] = X[M,K] * W[N,K]^T realised by aclnnMm with a strided
//     transposed *view* of W (no copy, no dimension swap);
//   * every call binds to the single AscendDevice stream.
//
// None of these functions allocates device memory; buffers come from the
// caller (Qwen3Runtime / KvCache / weight table).
class AscendOps {
 public:
  explicit AscendOps(AclWorkspace* workspace) : ws_(workspace) {}

  // ---- dtype -------------------------------------------------------------
  bool cast_f32_to_f16(const float* src, uint16_t* dst, int64_t n, std::string* err);
  bool cast_f16_to_f32(const uint16_t* src, float* dst, int64_t n, std::string* err);
  // Iteration-9 W2: strided-input variants that consume a column slice of a
  // fused [rows, row_stride] fp32 buffer directly (no split copy), writing a
  // contiguous [rows, cols] result.  Each is verified by a startup probe
  // against its contiguous twin (max|delta| < 1e-5).
  bool cast_f32_to_f16_strided(const float* src, int64_t rows, int64_t cols, int64_t row_stride,
                               uint16_t* dst, std::string* err);

  // ---- embedding ---------------------------------------------------------
  // table is F16 [vocab, hidden]; ids are INT64 [n_tokens] on device.
  bool embedding_lookup(const uint16_t* table, int64_t vocab, int64_t hidden,
                        const int64_t* ids, int64_t n_tokens, uint16_t* out_f16,
                        std::string* err);

  // ---- linear ------------------------------------------------------------
  bool linear_f16(const uint16_t* x_f16, int64_t m, int64_t k, const uint16_t* w_f16,
                  int64_t n, float* y_f32, std::string* err);

  // ---- normalisation -----------------------------------------------------
  bool rms_norm(const float* x, const float* gamma, double eps, int64_t rows, int64_t dim,
                float* y, float* rstd, std::string* err);
  bool per_head_rms_norm(const float* x, const float* gamma, double eps, int64_t rows,
                         int64_t n_heads, int64_t head_dim, float* y, float* rstd,
                         std::string* err);
  // Iteration-9 W2: per-head RMSNorm over a strided 3-D view [rows, n_heads,
  // head_dim] with row stride `row_stride` (element units) -- i.e. a column
  // slice of the fused qkv buffer -- writing a CONTIGUOUS [rows*n_heads,
  // head_dim] output.  Probe-verified against per_head_rms_norm.
  bool per_head_rms_norm_strided(const float* x, int64_t row_stride, const float* gamma,
                                 double eps, int64_t rows, int64_t n_heads, int64_t head_dim,
                                 float* y, float* rstd, std::string* err);

  // ---- rope --------------------------------------------------------------
  // out[t][h][i] = sum_d in[t][h][d] * rot[t][d][i];  rot is [n_tokens, D, D].
  bool rope_neox_bmm(const float* in, int64_t n_tokens, int64_t n_heads, int64_t head_dim,
                     const float* rot, float* out, std::string* err);

  // Iteration-10: ONE aclnnRopeWithSinCosCache launch applies the NEOX
  // half-split rotation to q AND k, indexed by the packed per-token positions
  // straight out of a [max_pos, head_dim] fp32 cos|sin cache (row = cos(half)
  // followed by sin(half), the layout the child probe established).  It
  // replaces the per-tick rotation-matrix gather plus the two RoPE
  // BatchMatMuls, and retires the 268 MB [max_pos, D, D] fp32 table.
  //   q_in  : [T, Nq*D] fp32 (already per-head RMSNorm'd)
  //   k_in  : [T, Nkv*D] fp32
  //   positions_dev : [T] int64 logical positions (the assembler's own buffer)
  //   q_out/k_out   : [T, Nq*D] / [T, Nkv*D] fp32
  bool rope_qk_sin_cos(const int64_t* positions_dev, const float* q_in, const float* k_in,
                       int64_t T, int64_t n_q_heads, int64_t n_kv_heads, int64_t head_dim,
                       const float* cos_sin_cache, int64_t max_pos, float* q_out, float* k_out,
                       std::string* err);
  // RoPE route evidence: "sin_cos_cache_fused" when the child probe verified the
  // op and it is selected, else "rotation_matrix_bmm" (the incumbent, always
  // compiled and exercised by the numeric oracle).
  static const char* rope_route();
  static bool rope_sin_cos_enabled();
  static void set_rope_sin_cos_enabled(bool on);
  // Iteration-13 A2c route evidence: "qk_f16_out" would mean aclnnRopeWithSinCosCache
  // emits the post-RoPE q (and the roped K) as fp16 directly, deleting the
  // per-layer q cast.  A2c was NOT shipped this iteration -- its two sibling
  // Vector ops (aclnnAddRmsNorm, aclnnSwiGlu) were both rejected at prepare with
  // 161002/EZ1009 for an fp32-in/fp16-out prototype combination, so a fourth
  // child probe had no information value against the dtype-neutral A4/A5 -- and
  // this flag is therefore never set: the route is live and truthfully
  // "fp32_out", never a literal in the API layer.  See V13_PERF.md section 3.
  static const char* rope_out_route();
  static bool rope_f16_out_enabled();
  static void set_rope_f16_out_enabled(bool on);

  // ---- elementwise -------------------------------------------------------
  bool mul_scale(const float* x, float scale, int64_t n, float* out, std::string* err);
  bool residual_add(const float* a, const float* b, int64_t n, float* out, std::string* err);
  // Iteration-9 W7: ONE aclnnAddRmsNorm launch replacing the residual_add +
  // rms_norm pair:  xOut = x1 + x2 (the new residual), yOut = rmsnorm(xOut,
  // gamma) (the next matmul input), rstdOut = the row rstd.  Probe-verified
  // against the incumbent pair (max|delta| < 1e-5) before selection.
  bool add_rms_norm_fused(const float* x1, const float* x2, const float* gamma, double eps,
                          int64_t rows, int64_t dim, float* y, float* rstd, float* sum_out,
                          std::string* err);
  // W7 route evidence: "add_rms_norm_fused" when the probe verified it and it
  // is selected, else "separate_add_then_norm".
  static const char* fused_residual_norm_route();
  static bool add_rms_norm_enabled();
  static void force_add_rms_norm(bool on);
  bool probe_add_rms_norm_route(std::string* err);
  // Iteration-13 A2a: the SAME aclnnAddRmsNorm launch, but `y2` (the normalized
  // next-matmul input) is emitted directly as fp16 while `sum_out` (the new
  // fp32 residual) and `rstd` stay fp32.  Because y2 feeds the next Cube op
  // through a mandatory fp32->fp16 cast anyway, writing it fp16 deletes that
  // cast launch with bit-identical bytes -- the residual/hidden stream never
  // becomes fp16.  Child-probe + in-process bit-identity gated.
  bool add_rms_norm_fused_f16y(const float* x1, const float* x2, const float* gamma, double eps,
                               int64_t rows, int64_t dim, uint16_t* y16, float* rstd,
                               float* sum_out, std::string* err);
  // "fp16_y2" when the fp16-output variant is verified and selected, else
  // "fp32_y2" (the incumbent).  Reported live by GET /v1/models.
  static const char* fused_residual_norm_out_route();
  static bool add_rms_norm_f16_y2_enabled();
  static void set_add_rms_norm_f16_y2(bool on);
  bool add_mask(float* scores, const float* mask, int64_t batches, int64_t rows, int64_t cols,
                int64_t scores_batch_stride, int64_t scores_row_stride, int64_t mask_row_stride,
                std::string* err);
  bool softmax_last_dim(const float* x, int64_t outer, int64_t inner, float* out,
                        std::string* err);
  // Iteration-10: aclnnSoftmax emitting fp16 directly from fp32 scores (the
  // child probe measured it bit-identical to cast_f32_to_f16 of the fp32
  // softmax), which deletes the separate probabilities cast inside the composed
  // attention.
  bool softmax_last_dim_f16_out(const float* x, int64_t outer, int64_t inner, uint16_t* out_f16,
                                std::string* err);
  static const char* attention_probs_route();
  static bool attention_probs_f16_out();
  static void set_attention_probs_f16_out(bool on);
  // Iteration-10: the composed attention's PV BatchMatMul writing the fp16
  // o_proj Cube input directly (child-probe verified bit-identical to casting
  // the fp32 result), which deletes the [T, Nq*D] attention cast.
  static const char* attention_out_route();
  static bool attention_out_f16();
  static void set_attention_out_f16(bool on);
  bool swiglu(const float* gate, const float* up, int64_t n, float* scratch, float* out,
              std::string* err);
  bool silu(const float* x, int64_t n, float* out, std::string* err);
  bool mul_tensors(const float* a, const float* b, int64_t n, float* out, std::string* err);
  // Iteration-9 W2: strided-input elementwise ops that consume a column slice
  // of the fused [rows, row_stride] gate_up buffer directly.  silu_strided and
  // mul_strided each issue ONE aclnn launch (same count as the contiguous
  // swiglu's silu+mul), so swiglu_fused_layout replaces swiglu with no extra
  // launches while reading the fused [rows, 2I] buffer with no split copy.
  bool silu_strided(const float* x, int64_t rows, int64_t cols, int64_t row_stride, float* out,
                    std::string* err);
  bool mul_strided(const float* a, const float* b, int64_t rows, int64_t cols,
                   int64_t b_row_stride, float* out, std::string* err);
  // out = silu(gate_up[:, :I]) * gate_up[:, I:2I], over the fused [rows, 2I]
  // buffer; scratch is a contiguous [rows*I] fp32 workspace.
  bool swiglu_fused_layout(const float* gate_up, int64_t rows, int64_t I, float* scratch,
                           float* out, std::string* err);
  // Iteration-10 W3: ONE aclnnSwiGlu launch over the CONTIGUOUS fused [rows, 2I]
  // buffer (dim = -1).  The child probe established that this op silus the
  // FIRST half -- exactly the frozen loader order concat(gate, up)
  // (qwen3_1.7b_contract.md:134) -- so the weight layout is never swapped.
  // fp32 in / fp32 out keeps the activation stream fp32 (plan.md 5.1.4).
  bool swiglu_contiguous(const float* gate_up, int64_t rows, int64_t I, float* out,
                         std::string* err);
  // W3 route evidence: "swi_glu_contiguous" when the child probe verified the op
  // and it is selected, else "silu_then_mul".  Reported live by GET /v1/models.
  static const char* swiglu_route();
  static bool swi_glu_enabled();
  static void set_swi_glu_enabled(bool on);
  // Iteration-13 A2b: ONE aclnnSwiGlu emitting the down_proj Cube input directly
  // as fp16 over the contiguous fused [rows, 2I] buffer, deleting the separate
  // [rows, I] fp32->fp16 cast.  Same op, same dim=-1, same silu-the-FIRST-half
  // order; only the output dtype changes.  Child-probe + bit-identity gated.
  bool swiglu_contiguous_f16_out(const float* gate_up, int64_t rows, int64_t I, uint16_t* out16,
                                 std::string* err);
  // "fp16_out" when verified and selected, else "fp32_out" (the incumbent).
  static const char* swiglu_out_route();
  static bool swi_glu_f16_out_enabled();
  static void set_swi_glu_f16_out(bool on);

  // ---- iteration-9 W2: fused-projection route evidence --------------------
  // Resolved once by the startup probe from the four strided-op probes and
  // METAINFER_FUSED_PROJ (off|qkv|gate_up|both).  Reported live in /v1/models.
  //   "qkv_fused+gate_up_fused" | "qkv_fused" | "gate_up_fused" | "none"
  static const char* fused_projection_route();
  static bool qkv_projection_fused();
  static bool gate_up_projection_fused();
  // Probes the four strided consumers against their contiguous twins on random
  // data (max|delta| < 1e-5) and records which projection families are fused.
  bool probe_fused_projection_routes(std::string* err);

  // ---- attention ---------------------------------------------------------
  // Grouped strided batch-matmul GQA attention.
  //   q        : [n_tokens, n_q_heads, head_dim]  (already scaled by 1/sqrt(D))
  //   k_cache  : [capacity, n_kv_heads, head_dim]
  //   v_cache  : [capacity, n_kv_heads, head_dim]
  //   scores   : [n_q_heads, n_tokens, kv_len] contiguous scratch
  //   probs    : same extent as scores
  //   out      : [n_tokens, n_q_heads, head_dim]
  // `mask` is a [n_tokens, kv_len] contiguous additive causal mask, or nullptr
  // for decode (kv_len == n_tokens_offset + n_tokens, nothing hidden).
  bool attention_gqa(const float* q, const float* k_cache, const float* v_cache,
                     int64_t capacity, int64_t n_tokens, int64_t n_q_heads, int64_t n_kv_heads,
                     int64_t head_dim, int64_t kv_len, const float* mask, float* scores,
                     float* probs, float* out, std::string* err);

  // Public wrapper over the internal 4-D-capable strided batch matmul, used by
  // the paged attention routes and their startup probes.
  bool batch_matmul_views(const TensorView& a, const TensorView& b, const TensorView& out,
                          const char* ctx, std::string* err);

  // ---- sampling ----------------------------------------------------------
  // `out_index_device` must point at a device int64 slot; the caller
  // synchronises and copies it back.
  bool argmax_device(const float* logits, int64_t vocab, int64_t* out_index_device,
                     std::string* err);
  // Batched greedy: [rows, vocab] -> [rows] int64 in one aclnnArgMax launch.
  bool argmax_rows_device(const float* logits, int64_t rows, int64_t vocab,
                          int64_t* out_index_device, std::string* err);
  // Iteration-9 W3: one batched op over [rows, vocab] that also returns the row
  // maximum, so a real non-finite guard survives the device-greedy tail (which
  // the plain-ArgMax path lost).  values_dev/indices_dev are [rows] fp32/int64.
  bool max_dim_rows_device(const float* logits, int64_t rows, int64_t vocab, float* values_dev,
                           int64_t* indices_dev, std::string* err);
  // [rows, vocab] -> [rows] fp32 absolute row max (aclnnAmax), for the
  // argmax+amax finiteness route.
  bool amax_rows_device(const float* logits, int64_t rows, int64_t vocab, float* out_dev,
                        std::string* err);

  // Decode greedy route evidence, resolved once by the startup probe.
  //   1 = max_dim_2d, 2 = argmax2d_amax, 3 = argmax2d, 4 = argmax_loop_1d, 0 = unresolved.
  static const char* decode_greedy_route();
  static int current_decode_greedy_route();
  static void force_decode_greedy_route(int route);
  // Observed tie-break of the selected route ("smallest_id" | "largest_id" |
  // "unknown"), measured by the probe -- never assumed.  Reported in /v1/models
  // as sampler.device_tie_break.
  static const char* decode_greedy_tie_break();
  // True when the selected route returns row maxima so a host isfinite() guard
  // actually runs (max_dim_2d / argmax2d_amax); false for argmax2d/loop.
  static bool decode_greedy_returns_values();
  bool probe_decode_greedy_route(std::string* err);

  // ---- paged KV cache ----------------------------------------------------
  // Writes `tokens` rows of fp32 K and V ([tokens, row_elems] each) into the
  // fp16 paged pool layer at the host-computed physical slots.  The layer pool
  // is viewed as [pool_rows, row_elems] where pool_rows == num_blocks*block_size
  // and slot_rows[t] == physical_block*block_size + block_offset.
  // Route "index_put" uses one aclnnIndexPutImpl per tensor; the guaranteed
  // route "memcpy_rows" uses one aclrtMemcpyAsync D2D per token per tensor.
  bool paged_kv_write(uint16_t* key_pool, uint16_t* value_pool, int64_t pool_rows,
                      int64_t row_elems, const float* k_f32, const float* v_f32,
                      uint16_t* k_f16_scratch, uint16_t* v_f16_scratch,
                      const int64_t* slot_rows_dev, const int64_t* slot_rows_host, int64_t tokens,
                      std::string* err, int64_t v_row_stride = -1);
  // Iteration-10: the same scatter with the fp32->fp16 conversion already done
  // by ONE merged cast over a contiguous [tokens, 2*row_elems] staging buffer
  // (V rows then K rows), instead of two separate casts.  Byte-identical pool
  // contents; one fewer launch per layer.
  bool paged_kv_write_precast(uint16_t* key_pool, uint16_t* value_pool, int64_t pool_rows,
                              int64_t row_elems, const uint16_t* k_f16, const uint16_t* v_f16,
                              const int64_t* slot_rows_dev, const int64_t* slot_rows_host,
                              int64_t tokens, std::string* err);
  // "merged_kv_cast" when the served write path issues one cast for K and V,
  // "separate_kv_casts" for the incumbent pair.
  static const char* kv_write_cast_route();
  static bool kv_write_cast_merged();
  static void set_kv_write_cast_merged(bool on);
  // Iteration-10 P0.5: the 1/sqrt(head_dim) attention scale is folded into a
  // DERIVED fp32 q_norm gamma at load time (loaded weight bytes are never
  // mutated), which deletes the per-layer mul_scale launch.
  // "folded_into_derived_q_gamma" | "separate_mul_scale".
  static const char* attention_scale_route();
  static bool attention_scale_folded();
  static void set_attention_scale_folded(bool on);

  // Gathers `n_indices` rows of a [pool_rows, head_dim] fp16 pool layer into a
  // dense fp16 scratch (one aclnnIndexSelect, the same op/dtype/dim-0 semantics
  // as embedding_lookup).
  bool paged_kv_gather(const uint16_t* pool_layer, int64_t pool_rows, int64_t head_dim,
                       const int64_t* index_dev, int64_t n_indices, uint16_t* out_f16,
                       std::string* err);
  // Iteration-13 A4: ONE aclnnIndexSelect over the LAYER-INTERLEAVED pool view
  // [2*pool_rows, head_dim] (row r = K row r for r < pool_rows, V row
  // r - pool_rows above it) with a doubled [2*n_indices] index, writing K rows
  // then V rows into one contiguous scratch.  Requires the K and V planes of
  // every layer to be adjacent in ONE allocation (PagedKvCache::planes_adjacent)
  // so the [2*pool_rows, head_dim] view is exact.  Byte-identical output.
  bool paged_kv_gather_merged(const uint16_t* pool_base, int64_t pool_rows, int64_t head_dim,
                              const int64_t* index2_dev, int64_t n_indices2, uint16_t* out_f16,
                              std::string* err);
  // Iteration-13 A4: ONE aclnnInplaceIndexCopy scattering the already-contiguous
  // merged fp16 [tokens, 2*row_elems] staging buffer (K columns then V columns)
  // into the interleaved pool through a doubled [2*tokens] slot index.
  bool paged_kv_write_merged(uint16_t* pool_base, int64_t pool_rows, int64_t row_elems,
                             const uint16_t* kv_f16_merged, const int64_t* slot_rows2_dev,
                             const int64_t* slot_rows2_host, int64_t tokens, std::string* err);

  // Row gather of a fp32 [src_rows, cols] matrix by a device int64 index.
  bool index_select_rows_f32(const float* src, int64_t src_rows, int64_t cols,
                             const int64_t* index_dev, int64_t n_sel, float* out,
                             std::string* err);

  // Additive mask over scores viewed as [B, heads, S] using an already
  // head-expanded [group][B][heads][S] mask: ONE same-shape aclnnAdd per group,
  // no broadcasting and no stride tricks (the op shape add_mask was proven with).
  bool add_mask_expanded(float* scores, const float* mask, int64_t B, int64_t heads, int64_t S,
                         std::string* err);
  // Iteration-10 P4.2: ONE aclnnAdd applying a [rows, cols] mask to every one of
  // `heads` contiguous score blocks, expressed as an EXPLICIT stride-0 expanded
  // view (dims {heads,rows,cols}, strides {0,mask_row_stride,1}, storage
  // {rows,mask_row_stride}).  The child probe measured this bit-exact against
  // the incumbent `heads` same-shape adds; the implicit [1,rows,cols] broadcast
  // variant is REJECTED -- it enqueues but fails the stream sync with 507057.
  bool add_mask_broadcast(float* scores, const float* mask, int64_t heads, int64_t rows,
                          int64_t cols, int64_t mask_row_stride, std::string* err);
  // "broadcast_stride0_add" when verified and selected, else
  // "per_head_same_shape_adds" (the incumbent, 16 launches per prefill row).
  static const char* prefill_mask_route();
  static bool prefill_mask_broadcast();
  static void set_prefill_mask_broadcast(bool on);
  // Iteration-13 A5: the prefill mask is replicated over the Nq query heads ON
  // THE HOST (the same memcpy-expansion technique the decode mask already uses),
  // so ONE same-shape aclnnAdd over [Nq*T, S] replaces the 16 per-head adds.
  // No broadcasting and no stride-0 view is involved -- the op shape is exactly
  // the one add_mask was proven with -- and the added bytes are bit-identical.
  // Gated by a mandatory size cap (see batch_assembler.cpp) so a long-context
  // chunked prefill can never be asked to fill and upload 16x its mask.
  bool add_mask_prefill_expanded(float* scores, const float* mask, int64_t heads, int64_t T,
                                 int64_t S, int64_t mask_row_stride, std::string* err);
  static bool prefill_mask_expand_enabled();
  static void set_prefill_mask_expand_enabled(bool on);
  // Live counters so the route string stays truthful when the cap forces a
  // fallback: how many prefill rows used the single expanded add vs the 16 adds.
  static uint64_t prefill_mask_expanded_calls();
  static uint64_t prefill_mask_per_head_calls();

  // Paged GQA decode attention over B rows sharing one padded key length.
  //   q     : [B, Nq, D] fp32 (pre-scaled)
  //   k/v   : gathered fp32 [B, Nkv, S, D]
  //   mask  : head-expanded [group][B, Nkv, S] additive mask, or nullptr
  //   scores/probs : [group][B*Nkv][S] fp32 scratch
  //   out   : [B, Nq, D] fp32
  // `fp16_operands` selects the probed fp16-in / fp32-out BatchMatMul route:
  // q, k and v are fp16 (k/v straight out of the paged gather, no fp32 mirror),
  // scores/probs stay fp32 and the probabilities are rounded to fp16 once for
  // the PV matmul.  The fp32 route keeps the inherited verified path.
  bool attention_paged_decode(const void* q, const void* k, const void* v, bool fp16_operands,
                              int64_t B, int64_t n_q_heads, int64_t n_kv_heads, int64_t head_dim,
                              int64_t s_max, const float* mask, float* scores, float* probs,
                              uint16_t* probs16, float* out, std::string* err);

  // ---- iteration-10 W1: the same composed GQA decode attention in two
  // mathematically identical launch layouts.  `attention_paged_decode`
  // dispatches to the one the startup probe verified.
  //   grouped   (incumbent, 9 launches): four `for g` loops; scores/probs are
  //             [group][B*Nkv][S] and the head-expanded mask is [g][b][n][S].
  //   collapsed (W1, 5 launches): q's storage [B, Nq, D] IS [B, Nkv, group, D]
  //             contiguous (kv-major head order), so the whole GQA group lives
  //             in the M dimension of ONE BatchMatMul; scores/probs are
  //             [B*Nkv][group][S] and the mask is [b][n][g][S].  Same byte
  //             count, no head expansion, no extra KV traffic.
  bool attention_paged_decode_grouped(const void* q, const void* k, const void* v,
                                      bool fp16_operands, int64_t B, int64_t n_q_heads,
                                      int64_t n_kv_heads, int64_t head_dim, int64_t s_max,
                                      const float* mask, float* scores, float* probs,
                                      uint16_t* probs16, float* out, std::string* err);
  // `out_f16` (optional) receives the PV product directly in fp16 when the
  // child-probed fp16-output BatchMatMul route is selected; `out` may then be
  // nullptr.  When the fp16 softmax route is selected, `probs` is unused.
  bool attention_paged_decode_collapsed(const void* q, const void* k, const void* v,
                                        bool fp16_operands, int64_t B, int64_t n_q_heads,
                                        int64_t n_kv_heads, int64_t head_dim, int64_t s_max,
                                        const float* mask, float* scores, float* probs,
                                        uint16_t* probs16, float* out, std::string* err,
                                        uint16_t* out_f16 = nullptr);
  // W1 route evidence: "group_collapsed_m_dim" when the probe verified the
  // collapsed layout against the incumbent at <=1e-5 and it is selected, else
  // "per_group_loop".  Reported live by GET /v1/models.
  static const char* decode_attention_group_layout();
  static bool decode_group_collapse_enabled();
  static void force_decode_group_collapse(bool on);

  // Paged GQA prefill attention for ONE ragged row.
  //   q_row : [q_len, Nq, D] fp32 (pre-scaled)
  //   k_row/v_row : pointers at this row's base inside [B, Nkv, S_max, D]
  //   mask  : [q_len, s_max_stride] causal additive mask (row stride s_max_stride)
  //   scores/probs : [group][Nkv][q_len][kv_len] fp32 scratch
  //   out_row : [q_len, Nq, D] fp32
  // `mask_head_expanded` (iteration-13 A5) selects the single host-expanded
  // [Nq*q_len, kv_len] mask add over the incumbent 16 per-head same-shape adds.
  bool attention_paged_prefill_row(const void* q_row, const void* k_row, const void* v_row,
                                   bool fp16_operands, int64_t q_len, int64_t kv_len,
                                   int64_t n_q_heads, int64_t n_kv_heads, int64_t head_dim,
                                   int64_t s_max_stride, const float* mask, float* scores,
                                   float* probs, uint16_t* probs16, float* out_row,
                                   std::string* err, bool mask_head_expanded = false);

  // ---- iteration-9 W1: fused GQA decode attention (route ladder A->D) -------
  // Route A: ONE aclnnIncreFlashAttentionV4 launch reading K/V straight from
  // the fp16 paged pool through each row's own int32 block table.
  //   q_f16   : [B, Nq, D] fp16, UNSCALED (scaleValue is applied inside the op)
  //   key_pool/value_pool : the per-layer pool viewed as
  //                         [num_blocks, block_size, n_kv_heads_pool, head_dim] fp16
  //   block_table_dev : [B, table_stride] int32 physical block ids
  //   actual_seq_lens_host : [B] int64 == past_length + 1 (copied at prepare)
  //   out_f16 : [B, Nq, D] fp16 (byte-identical to the [T, Nq*D] o_proj input
  //             at decode where T == B)
  bool attention_decode_fused_paged(const void* q_f16, uint16_t* key_pool, uint16_t* value_pool,
                                    int64_t num_blocks, int64_t block_size,
                                    int64_t n_kv_heads_pool, const int32_t* block_table_dev,
                                    int64_t table_stride, const int64_t* actual_seq_lens_host,
                                    int64_t B, int64_t n_q_heads, int64_t n_kv_heads,
                                    int64_t head_dim, double scale, uint16_t* out_f16,
                                    std::string* err);
  // Route B: ONE fused launch over the dense gathered [B, Nkv, S, D] fp16 K/V
  // with inputLayout "BNSD"; actualSeqLengths replaces the additive mask.
  bool attention_decode_fused_dense(const void* q_f16, const void* k_f16, const void* v_f16,
                                    const int64_t* actual_seq_lens_host, int64_t B,
                                    int64_t n_q_heads, int64_t n_kv_heads, int64_t head_dim,
                                    int64_t s_max, double scale, uint16_t* out_f16,
                                    std::string* err);

  // Decode attention route evidence, resolved once by the startup probe.
  //   1 = incre_flash_v4_paged_blocktable, 2 = incre_flash_dense_bnsd,
  //   3 = bmm_all_q_heads, 4 = paged_batched_composed_gqa, 0 = unresolved.
  static const char* decode_attention_route();
  static int current_decode_attention_route();
  static int accepted_decode_attention_routes();  // bitmask of probe-verified routes
  static void force_decode_attention_route(int route);  // 0 = auto (probe result)
  // True exactly when the served decode path uses the head-expanded composed
  // route C (gather repeats every KV head to all Nq query heads).  The batch
  // assembler and the batch validator both key their decode gather/mask
  // layout off this single predicate.
  static bool decode_attention_allheads();
  // Fused-op generation/layout variants recorded by the startup probe:
  //   paged: 1 = V4 "BSH", 2 = V4 "BNSD", 3 = V3 "BSH", 4 = V3 "BNSD"
  //   dense: 1 = V4 "BNSD", 2 = V2 "BNSD"
  // 0 makes the entry point walk its own ladder (probe use); a recorded value
  // pins the served path to exactly the verified variant (one prepare).
  static void set_paged_fused_variant(int variant);
  static int paged_fused_variant();
  static void set_dense_fused_variant(int variant);
  static int dense_fused_variant();
  // One-shot startup probe: builds a synthetic fixture with shuffled
  // non-contiguous physical blocks and verifies every candidate route against
  // the incumbent composed path (max|delta| <= 2e-3 and finiteness) before the
  // served path may select it.  Touched pool slots are returned (as slot rows)
  // so the caller can zero them on EVERY layer.
  bool probe_decode_attention_route(uint16_t* key_pool, uint16_t* value_pool, int64_t num_blocks,
                                    int64_t block_size, int64_t n_kv_heads_pool, int64_t head_dim,
                                    std::vector<int64_t>* touched_slots, std::string* err);

  // Set by the runtime's startup probe; reported in /v1/models as kv_attn_dtype.
  static void set_kv_attention_fp16(bool on);
  static bool kv_attention_fp16();

  // Route evidence reported verbatim by GET /v1/models.
  static const char* paged_kv_write_route();
  static const char* paged_kv_gather_route();
  // Iteration-13 A4 route evidence: "merged_index_copy_adjacent" / "index_copy" /
  // "memcpy_rows" / "unresolved" and "merged_index_select" / "index_select" /
  // "unused_paged_blocktable_fused_attention".  The merged routes may only be
  // served when the pool planes are adjacent AND the byte-identity probe passed.
  static bool paged_kv_merged_enabled();
  static void set_paged_kv_merged_enabled(bool on);
  // Per-direction selection, each with its own env kill-switch
  // (METAINFER_KV_WRITE=separate / METAINFER_KV_GATHER=separate) so the two
  // halves of A4 can be A/B'd independently.  Both also require the master
  // merged flag (planes adjacent AND the byte-identity probe passed).
  static bool paged_kv_write_merged();
  static void set_paged_kv_write_merged(bool on);
  static bool paged_kv_gather_merged();
  static void set_paged_kv_gather_merged(bool on);
  // Test/CLI overrides: 0 = auto (probe), 1 = index_copy, 2 = memcpy_rows.
  static void force_paged_kv_write_route(int route);
  static int current_paged_kv_write_route();
  // One-shot probe: verifies the batched D2D scatter write route against a host
  // reference before the served path may use it, and restores the probed slots.
  bool probe_paged_kv_write_route(uint16_t* key_pool, uint16_t* value_pool, int64_t pool_rows,
                                  int64_t row_elems, std::string* err);

 private:
  bool batch_matmul(const TensorView& a, const TensorView& b, const TensorView& out,
                    const char* ctx, std::string* err);
  bool rms_norm_impl(const float* x, const float* gamma, double eps, int64_t rows, int64_t dim,
                     float* y, float* rstd, std::string* err);

  AclWorkspace* ws_ = nullptr;
  // 0 = unknown, 1 = rstd shape {rows}, 2 = rstd shape {rows,1}
  int rstd_shape_mode_ = 0;
};

// Device-side KV write: rows [start_pos, start_pos+T) of a
// [capacity, n_kv_heads, head_dim] FP32 cache are one contiguous block.
bool kv_write_rows(float* cache, int64_t start_pos, const float* src, int64_t n_tokens,
                   int64_t row_elements, std::string* err);

}  // namespace metainfer
