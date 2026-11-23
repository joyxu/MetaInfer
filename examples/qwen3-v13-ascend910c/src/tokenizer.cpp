#include "metainfer/tokenizer.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "metainfer/status.hpp"
#include "metainfer/unicode_ranges.hpp"

namespace metainfer {

size_t Qwen3Tokenizer::MergePairHash::operator()(const MergePair& p) const {
  const size_t h1 = std::hash<std::string>{}(p.first);
  const size_t h2 = std::hash<std::string>{}(p.second);
  return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
}

bool Qwen3Tokenizer::load(const TokenizerData& data, std::string* err) {
  ready_ = false;
  id_to_token_.clear();
  token_to_id_.clear();
  merge_ranks_.clear();
  special_ids_.clear();
  special_by_length_.clear();
  special_tokens_.clear();

  auto fail = [&](const std::string& msg) { return set_error(err, msg); };

  if (!data.model.empty() && data.model != "gpt2") {
    return fail("Qwen3 tokenizer requires tokenizer.ggml.model=gpt2, got: " + data.model);
  }
  if (!data.pre.empty() && data.pre != "qwen2") {
    return fail("Qwen3 tokenizer requires tokenizer.ggml.pre=qwen2, got: " + data.pre);
  }
  if (data.tokens.empty()) return fail("tokenizer.ggml.tokens is empty");
  if (!data.token_type.empty() && data.token_type.size() != data.tokens.size()) {
    return fail("tokenizer.ggml.token_type length does not match tokens");
  }

  id_to_token_ = data.tokens;
  token_to_id_.reserve(id_to_token_.size() * 2);
  size_t duplicates = 0;
  for (size_t i = 0; i < id_to_token_.size(); ++i) {
    const std::string& tok = id_to_token_[i];
    auto inserted = token_to_id_.emplace(tok, static_cast<int32_t>(i));
    if (!inserted.second) ++duplicates;  // keep the smallest id deterministically

    const int32_t type = data.token_type.empty() ? kNormal : data.token_type[i];
    if (type == kControl || type == kUserDefined || type == kUnused) {
      special_ids_.insert(static_cast<int32_t>(i));
    }
  }
  if (duplicates > 0) {
    log_warn("tokenizer vocab contains " + std::to_string(duplicates) +
             " duplicate token strings; kept the smallest id for each");
  }

  merge_ranks_.reserve(data.merges.size() * 2);
  for (size_t rank = 0; rank < data.merges.size(); ++rank) {
    const std::string& merge = data.merges[rank];
    const size_t sep = merge.find(' ');
    if (sep == std::string::npos || sep == 0 || sep + 1 >= merge.size()) {
      return fail("invalid BPE merge at rank " + std::to_string(rank) + ": '" + merge + "'");
    }
    MergePair pair{merge.substr(0, sep), merge.substr(sep + 1)};
    merge_ranks_.emplace(std::move(pair), static_cast<int32_t>(rank));
  }

  const int32_t vocab = static_cast<int32_t>(id_to_token_.size());
  for (const auto& named : {std::make_pair(data.bos, "bos"), std::make_pair(data.eos, "eos"),
                             std::make_pair(data.pad, "pad")}) {
    if (named.first < -1 || named.first >= vocab) {
      return fail(std::string(named.second) + "_token_id " + std::to_string(named.first) +
                  " is outside the tokenizer vocabulary");
    }
    if (named.first >= 0) special_ids_.insert(named.first);
  }
  bos_ = data.bos;
  eos_ = data.eos;
  pad_ = data.pad;
  add_bos_ = data.add_bos;

  special_by_length_.reserve(special_ids_.size());
  for (int32_t id : special_ids_) {
    special_by_length_.emplace_back(id_to_token_[id], id);
    special_tokens_.push_back(id_to_token_[id]);
  }
  std::sort(special_by_length_.begin(), special_by_length_.end(),
            [](const auto& a, const auto& b) {
              if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
              return a.first < b.first;
            });
  std::sort(special_tokens_.begin(), special_tokens_.end());

  ready_ = true;
  return true;
}

bool Qwen3Tokenizer::is_special_id(int32_t id) const {
  return special_ids_.find(id) != special_ids_.end();
}

std::vector<std::string> Qwen3Tokenizer::bpe(const std::string& piece) const {
  std::vector<std::string> symbols;
  symbols.reserve(piece.size());
  for (unsigned char byte : piece) {
    symbols.push_back(byte_to_unicode_str(byte));
  }

  while (symbols.size() >= 2) {
    int32_t best_rank = std::numeric_limits<int32_t>::max();
    size_t best_i = 0;
    bool found = false;
    for (size_t i = 0; i + 1 < symbols.size(); ++i) {
      const auto it = merge_ranks_.find(MergePair{symbols[i], symbols[i + 1]});
      if (it != merge_ranks_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_i = i;
        found = true;
      }
    }
    if (!found) break;

    const std::string merged = symbols[best_i] + symbols[best_i + 1];
    std::vector<std::string> next;
    next.reserve(symbols.size());
    for (size_t i = 0; i < symbols.size();) {
      if (i == best_i) {
        next.push_back(merged);
        i += 2;
      } else if (i + 1 < symbols.size() && symbols[i] == symbols[best_i] &&
                 symbols[i + 1] == symbols[best_i + 1]) {
        // Merge every occurrence of the winning pair in one pass (identical
        // result to repeated single merges because the winning rank is unique
        // per pass and occurrences are disjoint).
        next.push_back(merged);
        i += 2;
      } else {
        next.push_back(std::move(symbols[i]));
        ++i;
      }
    }
    symbols = std::move(next);
  }
  return symbols;
}

std::vector<int32_t> Qwen3Tokenizer::encode_normal(const std::string& text) const {
  std::vector<int32_t> result;
  for (const std::string& piece : qwen2_pretokenize(text)) {
    for (const std::string& symbol : bpe(piece)) {
      const auto it = token_to_id_.find(symbol);
      if (it == token_to_id_.end()) {
        throw std::runtime_error("Qwen3 tokenizer vocabulary is missing BPE symbol '" + symbol +
                                 "' (refusing to emit <unk>)");
      }
      result.push_back(it->second);
    }
  }
  return result;
}

std::vector<int32_t> Qwen3Tokenizer::encode(const std::string& text,
                                            const EncodeOptions& opts) const {
  if (!ready_) throw std::runtime_error("Qwen3 tokenizer is not loaded");

  std::vector<int32_t> result;
  if ((opts.add_bos || add_bos_) && bos_ >= 0) result.push_back(bos_);

  if (!opts.parse_special || special_by_length_.empty()) {
    const std::vector<int32_t> normal = encode_normal(text);
    result.insert(result.end(), normal.begin(), normal.end());
  } else {
    size_t normal_begin = 0;
    size_t offset = 0;
    while (offset < text.size()) {
      int32_t special_id = -1;
      size_t special_len = 0;
      for (const auto& entry : special_by_length_) {
        if (text.compare(offset, entry.first.size(), entry.first) == 0 &&
            offset + entry.first.size() <= text.size()) {
          special_id = entry.second;
          special_len = entry.first.size();
          break;
        }
      }
      if (special_id < 0) {
        ++offset;
        continue;
      }
      if (normal_begin < offset) {
        const std::vector<int32_t> normal =
            encode_normal(text.substr(normal_begin, offset - normal_begin));
        result.insert(result.end(), normal.begin(), normal.end());
      }
      result.push_back(special_id);
      offset += special_len;
      normal_begin = offset;
    }
    if (normal_begin < text.size()) {
      const std::vector<int32_t> normal = encode_normal(text.substr(normal_begin));
      result.insert(result.end(), normal.begin(), normal.end());
    }
  }

  if (opts.add_eos && eos_ >= 0) result.push_back(eos_);
  return result;
}

std::string Qwen3Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
  if (!ready_) throw std::runtime_error("Qwen3 tokenizer is not loaded");

  std::string result;
  for (int32_t id : ids) {
    if (id < 0 || id >= static_cast<int32_t>(id_to_token_.size())) {
      throw std::out_of_range("token id " + std::to_string(id) + " outside Qwen3 vocabulary");
    }
    if (skip_special && is_special_id(id)) continue;

    const std::string& token = id_to_token_[id];
    if (is_special_id(id)) {
      result += token;  // special tokens are emitted verbatim
      continue;
    }
    size_t pos = 0;
    while (pos < token.size()) {
      const uint32_t cp = utf8_decode_next(token, &pos);
      uint8_t byte = 0;
      if (unicode_to_byte(cp, &byte)) {
        result.push_back(static_cast<char>(byte));
      } else {
        result += utf8_encode(cp);
      }
    }
  }
  return result;
}

}  // namespace metainfer
