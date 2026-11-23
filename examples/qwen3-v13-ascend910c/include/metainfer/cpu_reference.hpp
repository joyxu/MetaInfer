#pragma once

#include <cstdint>
#include <vector>

namespace metainfer {

// Independent CPU reference implementations for the numeric test harness.
// These are deliberately written directly from the mathematical definitions
// (no shared code with the aclnn device path).

namespace cpu_ref {

// IEEE-754 binary16 round-to-nearest-even conversion.
uint16_t cast_f32_to_f16(float x);
float cast_f16_to_f32(uint16_t h);

// y[r][c] = x[r][c] * rsqrt(mean(x[r]^2) + eps) * gamma[c]
void rms_norm(const float* x, const float* gamma, double eps, int64_t rows, int64_t dim,
              float* y);

// Per-head RMSNorm over [rows, n_heads, head_dim] acting on the last dim.
void per_head_rms_norm(const float* x, const float* gamma, double eps, int64_t rows,
                       int64_t n_heads, int64_t head_dim, float* y);

// NEOX RoPE: for each token t with rotation angles from positions[t]:
//   out[t][h][i]      = in[t][h][i]*cos_i - in[t][h][i+half]*sin_i      (i < half)
//   out[t][h][i+half] = in[t][h][i]*sin_i + in[t][h][i+half]*cos_i
// positions point into the precomputed [max_pos, half] sin/cos tables.
void rope_neox(const float* in, int64_t n_tokens, int64_t n_heads, int64_t head_dim,
               const std::vector<float>& cos_table, const std::vector<float>& sin_table,
               int64_t half, const std::vector<int32_t>& positions, float* out);

// Naive GQA attention with additive causal mask over an FP32 KV cache.
//   q        [n_tokens, n_q_heads, head_dim] (pre-scaled by 1/sqrt(D))
//   k_cache  [capacity, n_kv_heads, head_dim]
//   v_cache  [capacity, n_kv_heads, head_dim]
//   mask     [n_tokens, kv_len] additive (0 visible / -1e30 hidden) or empty
//   out      [n_tokens, n_q_heads, head_dim]
void attention_gqa(const float* q, const float* k_cache, const float* v_cache,
                   int64_t capacity, int64_t n_tokens, int64_t n_q_heads, int64_t n_kv_heads,
                   int64_t head_dim, int64_t kv_len, const float* mask, float* out);

// out[i] = silu(gate[i]) * up[i], silu(x) = x / (1 + exp(-x)).
void swiglu(const float* gate, const float* up, int64_t n, float* out);

// Y[M,N] = X[M,K] * W[N,K]^T with F16 inputs promoted to F32, F32 accumulate.
void linear_f16(const uint16_t* x, int64_t m, int64_t k, const uint16_t* w, int64_t n,
                float* y);

// Deterministic greedy: argmax with smallest-index tie-break.
int32_t greedy_argmax(const float* logits, int64_t vocab);

// KV write: copy rows [start, start+T) of a [capacity, row_elems] cache.
void kv_write_rows(float* cache, int64_t start_pos, const float* src, int64_t n_tokens,
                   int64_t row_elements);

// ---- paged KV oracles (explicit block translation, no shared device code) ---

// Writes `tokens` K/V rows ([tokens, nkv*d] fp32) into a fp16 paged pool laid
// out as [num_blocks][block_size][nkv][d], translating logical position
// past+i through `block_table` and rounding to fp16 at the same boundary the
// device writer uses.
void PagedKvWriteReference(int64_t block_size, int64_t nkv, int64_t d,
                           const std::vector<int32_t>& block_table, int64_t past, const float* k,
                           const float* v, int64_t tokens, std::vector<uint16_t>* pool_k,
                           std::vector<uint16_t>* pool_v);

// Decode attention over a fp16 paged pool: one query token per row, explicit
// per-row block translation, GQA head mapping h/(nq/nkv), fp32 online-free
// softmax over [0, past+1).  `q` is pre-scaled by 1/sqrt(d).
void PagedDecodeAttentionReference(const float* q, const std::vector<uint16_t>& pool_k,
                                   const std::vector<uint16_t>& pool_v, int64_t block_size,
                                   int64_t nkv, int64_t d, int64_t nq,
                                   const std::vector<std::vector<int32_t>>& block_tables,
                                   const std::vector<int64_t>& past_lengths, float* out);

// Ragged prefill attention over a fp16 paged pool.  Row r has q_lens[r] query
// tokens starting at logical position past_lengths[r]; the local token l sees
// [0, past+l].  `q` is packed [sum(q_lens), nq, d] and pre-scaled.
void PagedPrefillAttentionReference(const float* q, const std::vector<uint16_t>& pool_k,
                                    const std::vector<uint16_t>& pool_v, int64_t block_size,
                                    int64_t nkv, int64_t d, int64_t nq,
                                    const std::vector<std::vector<int32_t>>& block_tables,
                                    const std::vector<int64_t>& past_lengths,
                                    const std::vector<int64_t>& q_lens,
                                    const std::vector<int64_t>& row_offsets, float* out);

}  // namespace cpu_ref
}  // namespace metainfer
