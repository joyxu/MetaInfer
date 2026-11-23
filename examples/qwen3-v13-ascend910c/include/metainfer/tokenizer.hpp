#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace metainfer {

// Qwen3 byte-level BPE tokenizer (gpt2 vocab, qwen2 pre-tokenizer) plus the
// minimal single-turn Qwen3 chat template.  Data comes from the GGUF
// tokenizer.ggml.* metadata; see include/metainfer/model_loader.hpp.

struct ChatMessage {
  std::string role;
  std::string content;
  std::optional<std::string> reasoning_content;
};

struct TokenizerData {
  std::string model;   // must be "gpt2" (or empty)
  std::string pre;     // must be "qwen2" (or empty)
  std::vector<std::string> tokens;
  std::vector<std::string> merges;
  std::vector<int32_t> token_type;
  int32_t bos = -1;
  int32_t eos = -1;
  int32_t pad = -1;
  bool add_bos = false;
};

struct EncodeOptions {
  bool parse_special = true;
  bool add_bos = false;
  bool add_eos = false;
};

class Qwen3Tokenizer {
 public:
  // GGML token_type values.
  enum TokenType : int32_t {
    kNormal = 1,
    kUnknown = 2,
    kControl = 3,
    kUserDefined = 4,
    kUnused = 5,
    kByte = 6,
  };

  bool load(const TokenizerData& data, std::string* err);
  bool ready() const { return ready_; }

  // Throws std::runtime_error when a BPE symbol has no vocabulary entry or
  // when the tokenizer is not loaded; callers convert to error strings.
  std::vector<int32_t> encode(const std::string& text, const EncodeOptions& opts) const;
  std::string decode(const std::vector<int32_t>& ids, bool skip_special) const;

  // Single-turn Qwen3 template.  Accepts [system?, user]; returns a clear
  // error for anything the minimal template does not support.
  bool format_chat_prompt(const std::vector<ChatMessage>& messages,
                          bool add_generation_prompt, bool enable_thinking,
                          std::string* out, std::string* err) const;

  int32_t eos_token_id() const { return eos_; }
  int32_t bos_token_id() const { return bos_; }
  int32_t vocab_size() const { return static_cast<int32_t>(id_to_token_.size()); }
  bool is_special_id(int32_t id) const;
  const std::vector<std::string>& special_tokens() const { return special_tokens_; }

 private:
  struct MergePair {
    std::string first;
    std::string second;
    bool operator==(const MergePair& o) const { return first == o.first && second == o.second; }
  };
  struct MergePairHash {
    size_t operator()(const MergePair& p) const;
  };

  std::vector<int32_t> encode_normal(const std::string& text) const;
  std::vector<std::string> bpe(const std::string& piece) const;

  bool ready_ = false;
  bool add_bos_ = false;
  int32_t bos_ = -1;
  int32_t eos_ = -1;
  int32_t pad_ = -1;

  std::vector<std::string> id_to_token_;
  std::unordered_map<std::string, int32_t> token_to_id_;
  std::unordered_map<MergePair, int32_t, MergePairHash> merge_ranks_;
  std::unordered_set<int32_t> special_ids_;   // token_type in {3,4,5} plus bos/eos/pad
  std::vector<std::pair<std::string, int32_t>> special_by_length_;
  std::vector<std::string> special_tokens_;
};

// qwen2 pre-tokenizer split (hand-rolled ordered alternation matcher; see
// plan.md W6 for the exact pattern).
std::vector<std::string> qwen2_pretokenize(const std::string& text);

}  // namespace metainfer
