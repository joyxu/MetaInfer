#include "metainfer/unicode_ranges.hpp"

#include <array>
#include <mutex>
#include <unordered_map>

namespace metainfer {

namespace {

// Generated tables (kLetterRanges / kNumberRanges / kWhitespaceRanges /
// kByteToUnicodeCp).  Committed offline; see tools/gen_unicode_table.py.
#include "../src/unicode_table.inc"

std::array<std::string, 256> g_byte_to_unicode;
std::unordered_map<uint32_t, uint8_t> g_unicode_to_byte;
std::once_flag g_byte_maps_once;

void init_byte_maps() {
  for (int b = 0; b < 256; ++b) {
    g_byte_to_unicode[b] = utf8_encode(kByteToUnicodeCp[b]);
    g_unicode_to_byte[kByteToUnicodeCp[b]] = static_cast<uint8_t>(b);
  }
}

}  // namespace

bool unicode_in_ranges(const UnicodeRange* ranges, size_t count, uint32_t cp) {
  size_t lo = 0;
  size_t hi = count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (cp < ranges[mid].lo) {
      hi = mid;
    } else if (cp > ranges[mid].hi) {
      lo = mid + 1;
    } else {
      return true;
    }
  }
  return false;
}

bool cp_is_letter(uint32_t cp) {
  return unicode_in_ranges(kLetterRanges, sizeof(kLetterRanges) / sizeof(kLetterRanges[0]), cp);
}

bool cp_is_number(uint32_t cp) {
  return unicode_in_ranges(kNumberRanges, sizeof(kNumberRanges) / sizeof(kNumberRanges[0]), cp);
}

bool cp_is_space(uint32_t cp) {
  return unicode_in_ranges(kWhitespaceRanges,
                           sizeof(kWhitespaceRanges) / sizeof(kWhitespaceRanges[0]), cp);
}

bool cp_is_newline(uint32_t cp) { return cp == '\r' || cp == '\n'; }

uint32_t utf8_decode_next(const std::string& text, size_t* pos) {
  const size_t i = *pos;
  const uint8_t first = static_cast<uint8_t>(text[i]);
  uint32_t cp = first;
  size_t length = 1;
  if ((first & 0xE0) == 0xC0 && i + 1 < text.size()) {
    cp = first & 0x1Fu;
    length = 2;
  } else if ((first & 0xF0) == 0xE0 && i + 2 < text.size()) {
    cp = first & 0x0Fu;
    length = 3;
  } else if ((first & 0xF8) == 0xF0 && i + 3 < text.size()) {
    cp = first & 0x07u;
    length = 4;
  }
  bool valid = length > 1;
  for (size_t j = 1; j < length && valid; ++j) {
    const uint8_t next = static_cast<uint8_t>(text[i + j]);
    if ((next & 0xC0) != 0x80) {
      valid = false;
      break;
    }
    cp = (cp << 6) | (next & 0x3Fu);
  }
  if (!valid && length > 1) {
    cp = first;
    length = 1;
  }
  *pos = i + length;
  return cp;
}

std::string utf8_encode(uint32_t cp) {
  std::string out;
  if (cp <= 0x7F) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
  return out;
}

const std::string& byte_to_unicode_str(uint8_t byte) {
  std::call_once(g_byte_maps_once, init_byte_maps);
  return g_byte_to_unicode[byte];
}

bool unicode_to_byte(uint32_t cp, uint8_t* byte) {
  std::call_once(g_byte_maps_once, init_byte_maps);
  const auto it = g_unicode_to_byte.find(cp);
  if (it == g_unicode_to_byte.end()) return false;
  *byte = it->second;
  return true;
}

}  // namespace metainfer
