#pragma once

#include <cstdint>
#include <string>

namespace metainfer {

// Unicode property tables backing the qwen2 BPE pre-tokenizer.  The range
// tables live in src/unicode_table.inc (generated offline by
// tools/gen_unicode_table.py from unicodedata 15.0.0) and are consulted by
// binary search.
struct UnicodeRange {
  uint32_t lo;
  uint32_t hi;
};

bool unicode_in_ranges(const UnicodeRange* ranges, size_t count, uint32_t cp);

bool cp_is_letter(uint32_t cp);   // \p{L}
bool cp_is_number(uint32_t cp);   // \p{N}
bool cp_is_space(uint32_t cp);    // White_Space=Yes
bool cp_is_newline(uint32_t cp);  // \r or \n

// UTF-8 helpers.  decode_next reads one codepoint starting at `pos`
// (advancing `pos`); invalid bytes decode as single-byte Latin-1 style, the
// same recovery the reference tokenizer uses.
uint32_t utf8_decode_next(const std::string& text, size_t* pos);
std::string utf8_encode(uint32_t cp);

// GPT-2 bytes_to_unicode(): byte value -> visible Unicode codepoint string.
const std::string& byte_to_unicode_str(uint8_t byte);
// Inverse mapping: codepoint -> byte; returns false when `cp` is not in the
// byte-encoder alphabet.
bool unicode_to_byte(uint32_t cp, uint8_t* byte);

}  // namespace metainfer
