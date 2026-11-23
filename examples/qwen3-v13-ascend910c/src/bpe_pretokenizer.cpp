#include <string>
#include <vector>

#include "metainfer/tokenizer.hpp"
#include "metainfer/unicode_ranges.hpp"

namespace metainfer {

namespace {

struct Utf8Unit {
  uint32_t cp;
  size_t begin;
  size_t end;
};

std::vector<Utf8Unit> split_units(const std::string& text) {
  std::vector<Utf8Unit> units;
  size_t pos = 0;
  while (pos < text.size()) {
    const size_t begin = pos;
    const uint32_t cp = utf8_decode_next(text, &pos);
    units.push_back({cp, begin, pos});
  }
  return units;
}

char ascii_lower(char c) {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

// Case-insensitive ASCII match of `needle` at text[offset..].
bool ascii_ci_at(const std::string& text, size_t offset, const char* needle) {
  size_t len = 0;
  while (needle[len] != '\0') ++len;
  if (offset + len > text.size()) return false;
  for (size_t i = 0; i < len; ++i) {
    if (ascii_lower(text[offset + i]) != ascii_lower(needle[i])) return false;
  }
  return true;
}

// Match the UTF-8 bytes of `needle` (may contain U+2019) at text[offset..].
bool bytes_at_ci(const std::string& text, size_t offset, const std::string& needle) {
  if (offset + needle.size() > text.size()) return false;
  for (size_t i = 0; i < needle.size(); ++i) {
    if (ascii_lower(text[offset + i]) != ascii_lower(needle[i])) return false;
  }
  return true;
}

bool is_symbol_cp(uint32_t cp) {
  return !cp_is_space(cp) && !cp_is_letter(cp) && !cp_is_number(cp);
}

}  // namespace

// qwen2 pre-tokenizer pattern (plan.md W6), first matching alternative wins:
//   1  (?i:'s|'t|'re|'ve|'m|'ll|'d)          (ASCII and U+2019 apostrophes)
//   2  [^\r\n\p{L}\p{N}]?\p{L}+
//   3  \p{N}                                   (a SINGLE number codepoint)
//   4  ( ?)[^\s\p{L}\p{N}]+[\r\n]*             (at most one leading ASCII space)
//   5  \s*[\r\n]+
//   6  \s+(?!\S)
//   7  \s+
std::vector<std::string> qwen2_pretokenize(const std::string& text) {
  const std::vector<Utf8Unit> units = split_units(text);
  std::vector<std::string> pieces;
  const size_t n = units.size();

  auto add_piece = [&](size_t begin_unit, size_t end_unit) {
    if (begin_unit >= end_unit) return;
    pieces.push_back(
        text.substr(units[begin_unit].begin, units[end_unit - 1].end - units[begin_unit].begin));
  };

  static const char* kContractions[] = {"'re", "'ve", "'ll", "'s", "'t", "'m", "'d"};
  static const char* kContractionsU2019[] = {"\xe2\x80\x99re", "\xe2\x80\x99ve",
                                             "\xe2\x80\x99ll", "\xe2\x80\x99s",
                                             "\xe2\x80\x99t",  "\xe2\x80\x99m",
                                             "\xe2\x80\x99" "d"};

  size_t i = 0;
  while (i < n) {
    const size_t byte_offset = units[i].begin;

    // (1) contractions, longest-candidate-first within the fixed list order.
    bool matched_contraction = false;
    for (int which = 0; which < 2 && !matched_contraction; ++which) {
      for (int c = 0; c < 7; ++c) {
        const char* cand = (which == 0) ? kContractions[c] : kContractionsU2019[c];
        const std::string needle(cand);
        if (!bytes_at_ci(text, byte_offset, needle)) continue;
        const size_t end_byte = byte_offset + needle.size();
        size_t j = i;
        while (j < n && units[j].end <= end_byte) ++j;
        if (j == i) continue;
        add_piece(i, j);
        i = j;
        matched_contraction = true;
        break;
      }
    }
    if (matched_contraction) continue;

    // (2a) plain letter run.
    if (cp_is_letter(units[i].cp)) {
      size_t j = i + 1;
      while (j < n && cp_is_letter(units[j].cp)) ++j;
      add_piece(i, j);
      i = j;
      continue;
    }

    // (2b) one [^\r\n\p{L}\p{N}] prefix followed by a letter run.
    if (!cp_is_newline(units[i].cp) && is_symbol_cp(units[i].cp) && i + 1 < n &&
        cp_is_letter(units[i + 1].cp)) {
      size_t j = i + 2;
      while (j < n && cp_is_letter(units[j].cp)) ++j;
      add_piece(i, j);
      i = j;
      continue;
    }

    // (3) a single number codepoint.
    if (cp_is_number(units[i].cp)) {
      add_piece(i, i + 1);
      ++i;
      continue;
    }

    // (4) optional single ASCII space + symbol run + trailing newlines.
    {
      size_t symbol_begin = i;
      size_t symbol = i;
      if (units[symbol].cp == ' ' && symbol + 1 < n && is_symbol_cp(units[symbol + 1].cp)) {
        ++symbol;
      }
      if (symbol < n && is_symbol_cp(units[symbol].cp)) {
        size_t j = symbol + 1;
        while (j < n && is_symbol_cp(units[j].cp)) ++j;
        while (j < n && cp_is_newline(units[j].cp)) ++j;
        add_piece(symbol_begin, j);
        i = j;
        continue;
      }
    }

    // (5)/(6)/(7) whitespace runs: with newlines -> up to and including the
    // last newline; otherwise the whole run (end-of-string lookahead and the
    // plain \s+ alternative both consume the maximal run).
    if (cp_is_space(units[i].cp)) {
      size_t run_end = i + 1;
      bool have_newline = cp_is_newline(units[i].cp);
      size_t last_newline = have_newline ? i : static_cast<size_t>(-1);
      while (run_end < n && cp_is_space(units[run_end].cp)) {
        if (cp_is_newline(units[run_end].cp)) last_newline = run_end;
        ++run_end;
      }
      const size_t piece_end = (last_newline == static_cast<size_t>(-1)) ? run_end
                                                                         : last_newline + 1;
      add_piece(i, piece_end);
      i = piece_end;
      continue;
    }

    // Unreachable for valid classes; keep progress guaranteed.
    add_piece(i, i + 1);
    ++i;
  }

  return pieces;
}

}  // namespace metainfer
