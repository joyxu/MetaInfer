#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "metainfer/batch_types.hpp"

namespace metainfer {

struct SamplingParams {
  int32_t max_new_tokens = 128;
  int32_t top_k = 0;             // 0 = disabled
  float top_p = 1.0f;            // 1.0 = disabled
  float temperature = 0.0f;      // 0 = deterministic greedy
  uint64_t seed = 0;
  std::vector<int32_t> stop_token_ids;
};

// Counter-seeded per-request RNG state.  The draw key depends only on
// (request seed, generated index) so a sequence reproduces byte-identically no
// matter which batch row it occupied (continuous_batching.md §18).
struct SamplingRng {
  uint64_t seed = 0;
  uint64_t counter = 0;

  uint64_t draw_key() const {
    return splitmix64(seed ^ (counter * 0x9E3779B97F4A7C15ull));
  }
  static uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
};

// Row sampler hook consumed by the continuous scheduler.
class RowSampler {
 public:
  virtual ~RowSampler() = default;
  virtual int32_t SampleRow(const float* logits, int64_t vocab, const SamplingConfig& cfg,
                            uint64_t rng_counter, std::string* err) = 0;
};

// Pure host sampling policy over already-downloaded logits.
//
// Greedy uses a *relative tie epsilon*: among logits within rel_eps*|max| of
// the maximum the smallest id wins.  M=1 and M=16 aclnnMm and a padded-vs-tight
// softmax reduction tree differ in the last bits, so a strict argmax can flip
// on a near tie and break batch-1/batch-16 equivalence; the epsilon makes both
// paths choose identically whenever the gap is below eps, and fp32 noise
// (~1e-6 relative) can never flip a gap above eps.
class Sampler : public RowSampler {
 public:
  explicit Sampler(int32_t vocab_size) : vocab_size_(vocab_size) {}

  static constexpr float kGreedyTieEpsilon = 1e-3f;
  static float greedy_tie_epsilon() { return kGreedyTieEpsilon; }

  void reseed(uint64_t seed) { rng_.seed(seed); }
  int32_t sample(const std::vector<float>& logits, const SamplingParams& params);

  // Deterministic greedy: argmax with smallest-index tie-break.  Returns -1
  // when logits are empty or contain no finite value.
  static int32_t greedy_argmax(const std::vector<float>& logits);
  static int32_t greedy_argmax(const float* logits, int64_t vocab);
  static int32_t greedy_argmax_tie(const float* logits, int64_t vocab, float rel_eps);

  // Per-row entry point used by the continuous scheduler.  `rng_counter` is
  // the request's generated-token index; the draw never depends on the row.
  int32_t SampleRow(const float* logits, int64_t vocab, const SamplingConfig& cfg,
                    uint64_t rng_counter, std::string* err) override;

  int32_t vocab_size() const { return vocab_size_; }

 private:
  int32_t sample_with_rng(const float* logits, int64_t vocab, const SamplingConfig& cfg,
                          uint64_t draw_key);

  int32_t vocab_size_ = 0;
  std::mt19937_64 rng_{0};
  std::vector<float> scratch_;
  std::vector<int32_t> idx_;
};

}  // namespace metainfer
