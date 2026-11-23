#include "metainfer/qwen3_config.hpp"

#include <cstdio>
#include <sstream>

#include "metainfer/status.hpp"

namespace metainfer {

bool Qwen3Config::validate(std::string* err) const {
  auto bad = [&](const std::string& m) { return set_error(err, "Qwen3Config invalid: " + m); };
  if (hidden_size <= 0 || intermediate_size <= 0 || num_layers <= 0) return bad("non-positive size");
  if (num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0) return bad("non-positive head geometry");
  if (num_q_heads * head_dim != hidden_size) {
    return bad("Nq*D (" + std::to_string(num_q_heads * head_dim) + ") != H (" +
               std::to_string(hidden_size) + ")");
  }
  if (num_q_heads % num_kv_heads != 0) return bad("Nq % Nkv != 0 (GQA mapping impossible)");
  if (head_dim % 2 != 0) return bad("head_dim must be even for NEOX rotate_half");
  if (intermediate_size % 64 != 0) return bad("intermediate_size must be a multiple of 64");
  if (vocab_size <= 0) return bad("non-positive vocab");
  if (max_seq_len <= 0) return bad("non-positive max_seq_len");
  if (max_prefill_tokens <= 0 || max_prefill_tokens > max_seq_len) {
    return bad("max_prefill_tokens out of range");
  }
  if (gqa_group != num_q_heads / num_kv_heads) return bad("gqa_group mismatch");
  if (q_size != num_q_heads * head_dim) return bad("q_size mismatch");
  if (kv_size != num_kv_heads * head_dim) return bad("kv_size mismatch");
  return true;
}

std::string Qwen3Config::describe() const {
  std::ostringstream os;
  os << "architecture=qwen3 n_layer=" << num_layers << " dim=" << hidden_size
     << " hidden_dim=" << intermediate_size << " n_head=" << num_q_heads
     << " n_kv_head=" << num_kv_heads << " head_dim=" << head_dim
     << " vocab_size=" << vocab_size << " rope_theta=" << static_cast<double>(rope_theta)
     << " rms_eps=" << rms_norm_eps << " tie_word_embeddings="
     << (tie_word_embeddings ? "true" : "false")
     << " runtime seq_len=" << max_seq_len << " max_prefill_tokens=" << max_prefill_tokens
     // Iteration-9 W5.1 (I-7): these two are an FP32 DENSE reference for a single
     // 4096-token request (2 K/V * 28 layers * 8 heads * 128 dim * 4 bytes), NOT
     // the served paged fp16 pool.  They are labelled as such; the engine banner
     // prints the real paged fp16 figures (114688 / 7516192768) alongside them.
     << " ref_dense_fp32_kv_bytes_per_token=" << kv_bytes_per_token()
     << " single_request_dense_fp32_kv_bytes=" << kv_pool_bytes();
  return os.str();
}

}  // namespace metainfer
