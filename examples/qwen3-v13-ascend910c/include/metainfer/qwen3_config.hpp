#pragma once

#include <cstdint>
#include <string>

namespace metainfer {

// Frozen Qwen3-1.7B configuration.  Values are compiled constants; the loader
// validates the real GGUF metadata against them and fails hard on mismatch.
// It never silently switches the runtime to another model size.
struct Qwen3Config {
  int32_t hidden_size = 2048;         // H   == qwen3.embedding_length
  int32_t intermediate_size = 6144;   // I   == qwen3.feed_forward_length
  int32_t num_layers = 28;            // L   == qwen3.block_count
  int32_t num_q_heads = 16;           // Nq  == qwen3.attention.head_count
  int32_t num_kv_heads = 8;           // Nkv == qwen3.attention.head_count_kv
  int32_t head_dim = 128;             // D   == key_length == value_length
  int32_t vocab_size = 151936;        // V   == token_embd.weight logical[0]
  float rms_norm_eps = 1e-6f;
  float rope_theta = 1000000.0f;
  int32_t gguf_context = 40960;       // reference only
  bool tie_word_embeddings = true;
  int32_t max_seq_len = 4096;         // frozen max_context_length == KV capacity
  int32_t gqa_group = 2;              // Nq / Nkv
  int32_t q_size = 2048;              // Nq * D
  int32_t kv_size = 1024;             // Nkv * D
  int32_t max_prefill_tokens = 256;   // chunked-prefill chunk

  // Derived byte accounting (all computed in 64-bit).
  int64_t kv_bytes_per_token() const {
    return static_cast<int64_t>(2) * num_layers * num_kv_heads * head_dim * 4;
  }
  int64_t kv_pool_bytes() const { return kv_bytes_per_token() * max_seq_len; }

  // Validates internal consistency (H == Nq*D, Nq % Nkv == 0, ...).
  bool validate(std::string* err) const;

  std::string describe() const;
};

}  // namespace metainfer
