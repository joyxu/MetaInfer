#include "metainfer/cpu_reference.hpp"

#include <cmath>
#include <cstring>
#include <limits>

namespace metainfer {
namespace cpu_ref {

uint16_t cast_f32_to_f16(float x) {
  uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
  uint32_t man = bits & 0x7FFFFFu;

  if (exp == 128) {  // Inf / NaN
    return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x200u : 0u));
  }
  if (exp > 15) {  // overflow -> Inf
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (exp < -24) {  // underflow -> 0 (signed)
    return static_cast<uint16_t>(sign);
  }
  if (exp < -14) {  // subnormal
    man |= 0x800000u;
    const int32_t shift = -1 - exp;  // 14..24
    const uint32_t half_man = man >> shift;
    const uint32_t rem_mask = (1u << shift) - 1u;
    const uint32_t rem = man & rem_mask;
    const uint32_t halfway = 1u << (shift - 1);
    uint32_t result = half_man;
    if (rem > halfway || (rem == halfway && (half_man & 1u))) result += 1u;
    return static_cast<uint16_t>(sign | result);
  }
  // normal
  const uint32_t half_man = man >> 13;
  const uint32_t rem = man & 0x1FFFu;
  uint32_t result = half_man;
  if (rem > 0x1000u || (rem == 0x1000u && (half_man & 1u))) result += 1u;
  if (result & 0x400u) {  // mantissa carry into exponent
    result = 0u;
    const int32_t new_exp = exp + 1;
    if (new_exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp + 15) << 10));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 15) << 10) | result);
}

float cast_f16_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t man = h & 0x3FFu;
  uint32_t bits;
  if (exp == 0) {
    if (man == 0) {
      bits = sign;
    } else {
      uint32_t e = 127u - 15u + 1u;
      uint32_t m = man;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x3FFu;
      bits = sign | (e << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (man << 13);
  } else {
    bits = sign | ((exp + 127u - 15u) << 23) | (man << 13);
  }
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

void rms_norm(const float* x, const float* gamma, double eps, int64_t rows, int64_t dim,
              float* y) {
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * dim;
    double sumsq = 0.0;
    for (int64_t c = 0; c < dim; ++c) {
      sumsq += static_cast<double>(xr[c]) * static_cast<double>(xr[c]);
    }
    const double scale = 1.0 / std::sqrt(sumsq / static_cast<double>(dim) + eps);
    float* yr = y + r * dim;
    for (int64_t c = 0; c < dim; ++c) {
      yr[c] = static_cast<float>(static_cast<double>(xr[c]) * scale *
                                 static_cast<double>(gamma[c]));
    }
  }
}

void per_head_rms_norm(const float* x, const float* gamma, double eps, int64_t rows,
                       int64_t n_heads, int64_t head_dim, float* y) {
  // Identical math applied to each [head_dim] slice.
  rms_norm(x, gamma, eps, rows * n_heads, head_dim, y);
}

void rope_neox(const float* in, int64_t n_tokens, int64_t n_heads, int64_t head_dim,
               const std::vector<float>& cos_table, const std::vector<float>& sin_table,
               int64_t half, const std::vector<int32_t>& positions, float* out) {
  for (int64_t t = 0; t < n_tokens; ++t) {
    const int64_t pos = positions[static_cast<size_t>(t)];
    const float* cos_row = cos_table.data() + static_cast<size_t>(pos * half);
    const float* sin_row = sin_table.data() + static_cast<size_t>(pos * half);
    for (int64_t h = 0; h < n_heads; ++h) {
      const float* src = in + (t * n_heads + h) * head_dim;
      float* dst = out + (t * n_heads + h) * head_dim;
      for (int64_t i = 0; i < half; ++i) {
        const double c = cos_row[static_cast<size_t>(i)];
        const double s = sin_row[static_cast<size_t>(i)];
        dst[i] = static_cast<float>(src[i] * c - src[i + half] * s);
        dst[i + half] = static_cast<float>(src[i] * s + src[i + half] * c);
      }
    }
  }
}

void attention_gqa(const float* q, const float* k_cache, const float* v_cache, int64_t capacity,
                   int64_t n_tokens, int64_t n_q_heads, int64_t n_kv_heads, int64_t head_dim,
                   int64_t kv_len, const float* mask, float* out) {
  const int64_t group = n_q_heads / n_kv_heads;
  for (int64_t t = 0; t < n_tokens; ++t) {
    for (int64_t hq = 0; hq < n_q_heads; ++hq) {
      const int64_t hkv = hq / group;
      const float* qv = q + (t * n_q_heads + hq) * head_dim;

      std::vector<double> probs(static_cast<size_t>(kv_len));
      double max_score = -1e300;
      for (int64_t s = 0; s < kv_len; ++s) {
        const float* kv = k_cache + (s * n_kv_heads + hkv) * head_dim;
        double dot = 0.0;
        for (int64_t d = 0; d < head_dim; ++d) {
          dot += static_cast<double>(qv[d]) * static_cast<double>(kv[d]);
        }
        if (mask != nullptr) dot += static_cast<double>(mask[t * kv_len + s]);
        probs[static_cast<size_t>(s)] = dot;
        if (dot > max_score) max_score = dot;
      }
      double denom = 0.0;
      for (int64_t s = 0; s < kv_len; ++s) {
        probs[static_cast<size_t>(s)] = std::exp(probs[static_cast<size_t>(s)] - max_score);
        denom += probs[static_cast<size_t>(s)];
      }
      float* ov = out + (t * n_q_heads + hq) * head_dim;
      for (int64_t d = 0; d < head_dim; ++d) {
        double acc = 0.0;
        for (int64_t s = 0; s < kv_len; ++s) {
          acc += probs[static_cast<size_t>(s)] *
                 static_cast<double>(v_cache[(s * n_kv_heads + hkv) * head_dim + d]);
        }
        ov[d] = static_cast<float>(acc / denom);
      }
    }
  }
}

void swiglu(const float* gate, const float* up, int64_t n, float* out) {
  for (int64_t i = 0; i < n; ++i) {
    const double g = gate[i];
    const double s = g / (1.0 + std::exp(-g));
    out[i] = static_cast<float>(s * static_cast<double>(up[i]));
  }
}

void linear_f16(const uint16_t* x, int64_t m, int64_t k, const uint16_t* w, int64_t n, float* y) {
  for (int64_t row = 0; row < m; ++row) {
    for (int64_t col = 0; col < n; ++col) {
      double acc = 0.0;
      for (int64_t i = 0; i < k; ++i) {
        acc += static_cast<double>(cast_f16_to_f32(x[row * k + i])) *
               static_cast<double>(cast_f16_to_f32(w[col * k + i]));
      }
      y[row * n + col] = static_cast<float>(acc);
    }
  }
}

int32_t greedy_argmax(const float* logits, int64_t vocab) {
  int32_t best = -1;
  float best_value = -std::numeric_limits<float>::infinity();
  for (int64_t i = 0; i < vocab; ++i) {
    if (logits[i] > best_value) {
      best_value = logits[i];
      best = static_cast<int32_t>(i);
    }
  }
  return best;
}

void kv_write_rows(float* cache, int64_t start_pos, const float* src, int64_t n_tokens,
                   int64_t row_elements) {
  std::memcpy(cache + start_pos * row_elements, src,
              static_cast<size_t>(n_tokens * row_elements) * sizeof(float));
}

}  // namespace cpu_ref
}  // namespace metainfer

namespace metainfer {

// ---------------------------------------------------------------------------
// Paged KV oracles: explicit block translation written directly from the
// address model, with no code shared with the device path.
// ---------------------------------------------------------------------------

namespace {

inline size_t paged_slot(int64_t block_size, int64_t logical_pos,
                         const std::vector<int32_t>& block_table) {
  const int64_t lb = logical_pos / block_size;
  const int64_t off = logical_pos % block_size;
  return static_cast<size_t>(block_table[static_cast<size_t>(lb)]) *
             static_cast<size_t>(block_size) +
         static_cast<size_t>(off);
}

}  // namespace

void cpu_ref::PagedKvWriteReference(int64_t block_size, int64_t nkv, int64_t d,
                                    const std::vector<int32_t>& block_table, int64_t past,
                                    const float* k, const float* v, int64_t tokens,
                                    std::vector<uint16_t>* pool_k, std::vector<uint16_t>* pool_v) {
  const int64_t row = nkv * d;
  for (int64_t t = 0; t < tokens; ++t) {
    const size_t slot = paged_slot(block_size, past + t, block_table);
    const size_t base = slot * static_cast<size_t>(row);
    for (int64_t i = 0; i < row; ++i) {
      (*pool_k)[base + static_cast<size_t>(i)] =
          cpu_ref::cast_f32_to_f16(k[static_cast<size_t>(t * row + i)]);
      (*pool_v)[base + static_cast<size_t>(i)] =
          cpu_ref::cast_f32_to_f16(v[static_cast<size_t>(t * row + i)]);
    }
  }
}

void cpu_ref::PagedDecodeAttentionReference(const float* q, const std::vector<uint16_t>& pool_k,
                                            const std::vector<uint16_t>& pool_v,
                                            int64_t block_size, int64_t nkv, int64_t d, int64_t nq,
                                            const std::vector<std::vector<int32_t>>& block_tables,
                                            const std::vector<int64_t>& past_lengths, float* out) {
  const int64_t B = static_cast<int64_t>(block_tables.size());
  const int64_t group = nq / nkv;
  const int64_t row = nkv * d;
  for (int64_t b = 0; b < B; ++b) {
    const int64_t total = past_lengths[static_cast<size_t>(b)] + 1;
    std::vector<float> probs(static_cast<size_t>(total), 0.0f);
    for (int64_t h = 0; h < nq; ++h) {
      const int64_t n = h / group;
      const float* qh = q + static_cast<size_t>(b * nq + h) * static_cast<size_t>(d);
      float maxs = -std::numeric_limits<float>::infinity();
      for (int64_t s = 0; s < total; ++s) {
        const size_t slot = paged_slot(block_size, s, block_tables[static_cast<size_t>(b)]);
        const uint16_t* kp = pool_k.data() + slot * static_cast<size_t>(row) +
                             static_cast<size_t>(n * d);
        double acc = 0.0;
        for (int64_t i = 0; i < d; ++i) {
          acc += static_cast<double>(qh[i]) * static_cast<double>(cpu_ref::cast_f16_to_f32(kp[i]));
        }
        probs[static_cast<size_t>(s)] = static_cast<float>(acc);
        if (probs[static_cast<size_t>(s)] > maxs) maxs = probs[static_cast<size_t>(s)];
      }
      double sum = 0.0;
      for (int64_t s = 0; s < total; ++s) {
        const double e = std::exp(static_cast<double>(probs[static_cast<size_t>(s)]) -
                                  static_cast<double>(maxs));
        probs[static_cast<size_t>(s)] = static_cast<float>(e);
        sum += e;
      }
      float* oh = out + static_cast<size_t>(b * nq + h) * static_cast<size_t>(d);
      for (int64_t i = 0; i < d; ++i) oh[i] = 0.0f;
      for (int64_t s = 0; s < total; ++s) {
        const size_t slot = paged_slot(block_size, s, block_tables[static_cast<size_t>(b)]);
        const uint16_t* vp = pool_v.data() + slot * static_cast<size_t>(row) +
                             static_cast<size_t>(n * d);
        const float p = probs[static_cast<size_t>(s)] / static_cast<float>(sum);
        for (int64_t i = 0; i < d; ++i) {
          oh[i] += p * cpu_ref::cast_f16_to_f32(vp[i]);
        }
      }
    }
  }
}

void cpu_ref::PagedPrefillAttentionReference(
    const float* q, const std::vector<uint16_t>& pool_k, const std::vector<uint16_t>& pool_v,
    int64_t block_size, int64_t nkv, int64_t d, int64_t nq,
    const std::vector<std::vector<int32_t>>& block_tables,
    const std::vector<int64_t>& past_lengths, const std::vector<int64_t>& q_lens,
    const std::vector<int64_t>& row_offsets, float* out) {
  const int64_t B = static_cast<int64_t>(block_tables.size());
  const int64_t group = nq / nkv;
  const int64_t row = nkv * d;
  for (int64_t b = 0; b < B; ++b) {
    const int64_t past = past_lengths[static_cast<size_t>(b)];
    const int64_t ql = q_lens[static_cast<size_t>(b)];
    const int64_t off = row_offsets[static_cast<size_t>(b)];
    const int64_t total = past + ql;
    std::vector<float> probs(static_cast<size_t>(total), 0.0f);
    for (int64_t l = 0; l < ql; ++l) {
      const int64_t visible = past + l + 1;
      for (int64_t h = 0; h < nq; ++h) {
        const int64_t n = h / group;
        const float* qh =
            q + static_cast<size_t>(off + l) * static_cast<size_t>(nq * d) +
            static_cast<size_t>(h * d);
        float maxs = -std::numeric_limits<float>::infinity();
        for (int64_t s = 0; s < visible; ++s) {
          const size_t slot = paged_slot(block_size, s, block_tables[static_cast<size_t>(b)]);
          const uint16_t* kp =
              pool_k.data() + slot * static_cast<size_t>(row) + static_cast<size_t>(n * d);
          double acc = 0.0;
          for (int64_t i = 0; i < d; ++i) {
            acc += static_cast<double>(qh[i]) * static_cast<double>(cpu_ref::cast_f16_to_f32(kp[i]));
          }
          probs[static_cast<size_t>(s)] = static_cast<float>(acc);
          if (probs[static_cast<size_t>(s)] > maxs) maxs = probs[static_cast<size_t>(s)];
        }
        double sum = 0.0;
        for (int64_t s = 0; s < visible; ++s) {
          const double e = std::exp(static_cast<double>(probs[static_cast<size_t>(s)]) -
                                    static_cast<double>(maxs));
          probs[static_cast<size_t>(s)] = static_cast<float>(e);
          sum += e;
        }
        float* oh = out + static_cast<size_t>(off + l) * static_cast<size_t>(nq * d) +
                    static_cast<size_t>(h * d);
        for (int64_t i = 0; i < d; ++i) oh[i] = 0.0f;
        for (int64_t s = 0; s < visible; ++s) {
          const size_t slot = paged_slot(block_size, s, block_tables[static_cast<size_t>(b)]);
          const uint16_t* vp =
              pool_v.data() + slot * static_cast<size_t>(row) + static_cast<size_t>(n * d);
          const float p = probs[static_cast<size_t>(s)] / static_cast<float>(sum);
          for (int64_t i = 0; i < d; ++i) oh[i] += p * cpu_ref::cast_f16_to_f32(vp[i]);
        }
      }
    }
  }
}

}  // namespace metainfer
