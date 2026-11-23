#include "metainfer/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "metainfer/status.hpp"

namespace metainfer {

int32_t Sampler::greedy_argmax(const std::vector<float>& logits) {
  int32_t best = -1;
  float best_value = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < logits.size(); ++i) {
    const float v = logits[i];
    if (!std::isfinite(v)) continue;
    if (v > best_value) {  // strict >: smallest id wins exact ties
      best_value = v;
      best = static_cast<int32_t>(i);
    }
  }
  return best;
}

int32_t Sampler::sample(const std::vector<float>& logits, const SamplingParams& params) {
  if (logits.empty()) return -1;
  const int64_t vocab = static_cast<int64_t>(logits.size());

  if (params.temperature <= 0.0f) {
    return greedy_argmax(logits);
  }

  // temperature softmax + top-k + top-p, sampled from the seeded mt19937_64.
  scratch_.assign(logits.begin(), logits.end());
  const float inv_t = 1.0f / params.temperature;
  float max_logit = -std::numeric_limits<float>::infinity();
  for (float v : scratch_) {
    if (std::isfinite(v) && v > max_logit) max_logit = v;
  }
  if (!std::isfinite(max_logit)) return greedy_argmax(logits);
  for (float& v : scratch_) {
    v = std::isfinite(v) ? std::exp((v - max_logit) * inv_t) : 0.0f;
  }

  // No truncation requested (top_k disabled, top_p == 1): a single
  // cumulative-probability scan in id order samples the identical
  // distribution without sorting 151,936 entries per token.  This path is
  // what OpenAI's default temperature > 0 requests hit.
  const bool top_k_off = !(params.top_k > 0 && params.top_k < vocab);
  const bool top_p_off = !(params.top_p > 0.0f && params.top_p < 1.0f);
  if (top_k_off && top_p_off) {
    double total = 0.0;
    for (float v : scratch_) total += static_cast<double>(v);
    if (total <= 0.0 || !std::isfinite(total)) return greedy_argmax(logits);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const double target = uniform(rng_) * total;
    double running = 0.0;
    for (int64_t i = 0; i < vocab; ++i) {
      running += static_cast<double>(scratch_[static_cast<size_t>(i)]);
      if (running >= target) return static_cast<int32_t>(i);
    }
    return static_cast<int32_t>(vocab - 1);
  }

  idx_.resize(static_cast<size_t>(vocab));
  std::iota(idx_.begin(), idx_.end(), 0);

  int64_t candidate_count = vocab;
  if (params.top_k > 0 && params.top_k < vocab) {
    candidate_count = params.top_k;
    std::partial_sort(idx_.begin(), idx_.begin() + candidate_count, idx_.end(),
                      [&](int32_t a, int32_t b) {
                        if (scratch_[static_cast<size_t>(a)] != scratch_[static_cast<size_t>(b)]) {
                          return scratch_[static_cast<size_t>(a)] > scratch_[static_cast<size_t>(b)];
                        }
                        return a < b;  // deterministic tie-break by id
                      });
  } else {
    std::sort(idx_.begin(), idx_.end(), [&](int32_t a, int32_t b) {
      if (scratch_[static_cast<size_t>(a)] != scratch_[static_cast<size_t>(b)]) {
        return scratch_[static_cast<size_t>(a)] > scratch_[static_cast<size_t>(b)];
      }
      return a < b;
    });
  }

  double total = 0.0;
  for (int64_t i = 0; i < candidate_count; ++i) {
    total += scratch_[static_cast<size_t>(idx_[static_cast<size_t>(i)])];
  }

  int64_t keep = candidate_count;
  if (params.top_p > 0.0f && params.top_p < 1.0f) {
    double cumulative = 0.0;
    keep = 0;
    for (int64_t i = 0; i < candidate_count; ++i) {
      cumulative += scratch_[static_cast<size_t>(idx_[static_cast<size_t>(i)])];
      keep = i + 1;
      if (total > 0.0 && cumulative >= static_cast<double>(params.top_p) * total) break;
    }
    if (keep <= 0) keep = 1;
    double kept = 0.0;
    for (int64_t i = 0; i < keep; ++i) {
      kept += scratch_[static_cast<size_t>(idx_[static_cast<size_t>(i)])];
    }
    total = kept;
  }

  if (total <= 0.0 || !std::isfinite(total)) return greedy_argmax(logits);

  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  double target = uniform(rng_) * total;
  double running = 0.0;
  for (int64_t i = 0; i < keep; ++i) {
    running += scratch_[static_cast<size_t>(idx_[static_cast<size_t>(i)])];
    if (running >= target) return idx_[static_cast<size_t>(i)];
  }
  return idx_[static_cast<size_t>(keep - 1)];
}

int32_t Sampler::greedy_argmax(const float* logits, int64_t vocab) {
  int32_t best = -1;
  float best_value = -std::numeric_limits<float>::infinity();
  for (int64_t i = 0; i < vocab; ++i) {
    const float v = logits[i];
    if (!std::isfinite(v)) continue;
    if (v > best_value) {  // strict >: smallest id wins exact ties
      best_value = v;
      best = static_cast<int32_t>(i);
    }
  }
  return best;
}

int32_t Sampler::greedy_argmax_tie(const float* logits, int64_t vocab, float rel_eps) {
  if (vocab <= 0 || logits == nullptr) return -1;
  const int32_t argmax = greedy_argmax(logits, vocab);
  if (argmax < 0) return -1;
  const float top = logits[argmax];
  const float abs_top = std::fabs(top);
  const float threshold = top - rel_eps * (abs_top > 1.0f ? abs_top : 1.0f);
  for (int64_t i = 0; i < vocab; ++i) {
    const float v = logits[i];
    if (!std::isfinite(v)) continue;
    if (v >= threshold) return static_cast<int32_t>(i);  // smallest id inside the tie band
  }
  return argmax;
}

int32_t Sampler::sample_with_rng(const float* logits, int64_t vocab, const SamplingConfig& cfg,
                                 uint64_t draw_key) {
  if (cfg.temperature <= 0.0f) return greedy_argmax_tie(logits, vocab, kGreedyTieEpsilon);

  scratch_.resize(static_cast<size_t>(vocab));
  const float inv_t = 1.0f / cfg.temperature;
  float max_logit = -std::numeric_limits<float>::infinity();
  for (int64_t i = 0; i < vocab; ++i) {
    const float v = logits[i];
    scratch_[static_cast<size_t>(i)] = v;
    if (std::isfinite(v) && v > max_logit) max_logit = v;
  }
  if (!std::isfinite(max_logit)) return greedy_argmax_tie(logits, vocab, kGreedyTieEpsilon);
  for (int64_t i = 0; i < vocab; ++i) {
    float& v = scratch_[static_cast<size_t>(i)];
    v = std::isfinite(v) ? std::exp((v - max_logit) * inv_t) : 0.0f;
  }

  const bool top_k_off = !(cfg.top_k > 0 && cfg.top_k < vocab);
  const bool top_p_off = !(cfg.top_p > 0.0f && cfg.top_p < 1.0f);
  std::mt19937_64 local_rng(draw_key);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);

  if (top_k_off && top_p_off) {
    double total = 0.0;
    for (int64_t i = 0; i < vocab; ++i) total += static_cast<double>(scratch_[static_cast<size_t>(i)]);
    if (total <= 0.0 || !std::isfinite(total)) {
      return greedy_argmax_tie(logits, vocab, kGreedyTieEpsilon);
    }
    const double target = uniform(local_rng) * total;
    double running = 0.0;
    for (int64_t i = 0; i < vocab; ++i) {
      running += static_cast<double>(scratch_[static_cast<size_t>(i)]);
      if (running >= target) return static_cast<int32_t>(i);
    }
    return static_cast<int32_t>(vocab - 1);
  }

  idx_.resize(static_cast<size_t>(vocab));
  std::iota(idx_.begin(), idx_.end(), 0);
  int64_t candidate_count = vocab;
  if (!top_k_off) {
    candidate_count = cfg.top_k;
    std::partial_sort(idx_.begin(), idx_.begin() + candidate_count, idx_.end(),
                      [&](int32_t a, int32_t b) {
                        if (scratch_[static_cast<size_t>(a)] != scratch_[static_cast<size_t>(b)]) {
                          return scratch_[static_cast<size_t>(a)] > scratch_[static_cast<size_t>(b)];
                        }
                        return a < b;
                      });
  } else {
    std::sort(idx_.begin(), idx_.end(), [&](int32_t a, int32_t b) {
      if (scratch_[static_cast<size_t>(a)] != scratch_[static_cast<size_t>(b)]) {
        return scratch_[static_cast<size_t>(a)] > scratch_[static_cast<size_t>(b)];
      }
      return a < b;
    });
  }
  double total = 0.0;
  for (int64_t i = 0; i < candidate_count; ++i) {
    total += scratch_[static_cast<size_t>(idx_[static_cast<size_t>(i)])];
  }
  int64_t keep = candidate_count;
  if (!top_p_off) {
    double cumulative = 0.0;
    keep = 0;
    for (int64_t i = 0; i < candidate_count; ++i) {
      cumulative += scratch_[static_cast<size_t>(idx_[static_cast<size_t>(i)])];
      keep = i + 1;
      if (total > 0.0 && cumulative >= static_cast<double>(cfg.top_p) * total) break;
    }
    if (keep <= 0) keep = 1;
    double kept = 0.0;
    for (int64_t i = 0; i < keep; ++i) {
      kept += scratch_[static_cast<size_t>(idx_[static_cast<size_t>(i)])];
    }
    total = kept;
  }
  if (total <= 0.0 || !std::isfinite(total)) return greedy_argmax_tie(logits, vocab, kGreedyTieEpsilon);
  const double target = uniform(local_rng) * total;
  double running = 0.0;
  for (int64_t i = 0; i < keep; ++i) {
    running += scratch_[static_cast<size_t>(idx_[static_cast<size_t>(i)])];
    if (running >= target) return idx_[static_cast<size_t>(i)];
  }
  return idx_[static_cast<size_t>(keep - 1)];
}

int32_t Sampler::SampleRow(const float* logits, int64_t vocab, const SamplingConfig& cfg,
                           uint64_t rng_counter, std::string* err) {
  if (logits == nullptr || vocab <= 0) {
    set_error(err, "SampleRow received an empty logits row");
    return -1;
  }
  SamplingRng rng{cfg.seed, rng_counter};
  const int32_t token = sample_with_rng(logits, vocab, cfg, rng.draw_key());
  if (token < 0 || token >= static_cast<int32_t>(vocab)) {
    set_error(err, "sampler produced out-of-range token " + std::to_string(token));
    return -1;
  }
  return token;
}

}  // namespace metainfer
