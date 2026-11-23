#include "metainfer/json.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace metainfer {

namespace {
const std::string kEmptyString;
const std::vector<JsonValue> kEmptyArray;

void append_utf8(std::string* out, uint32_t cp) {
  if (cp <= 0x7F) {
    out->push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FF) {
    out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0xFFFF) {
    out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

class Parser {
 public:
  Parser(const std::string& text) : s_(text) {}

  bool parse(JsonValue* out, std::string* err) {
    skip_ws();
    if (!value(out, err)) return false;
    skip_ws();
    if (pos_ != s_.size()) return fail(err, "trailing characters after JSON value");
    return true;
  }

 private:
  bool fail(std::string* err, const std::string& msg) const {
    if (err != nullptr) {
      *err = "json parse error at offset " + std::to_string(pos_) + ": " + msg;
    }
    return false;
  }

  void skip_ws() {
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool value(JsonValue* out, std::string* err) {
    if (pos_ >= s_.size()) return fail(err, "unexpected end of input");
    if (depth_ > 64) return fail(err, "nesting too deep");
    const char c = s_[pos_];
    if (c == '{') return object(out, err);
    if (c == '[') return array(out, err);
    if (c == '"') {
      std::string str;
      if (!string(&str, err)) return false;
      *out = JsonValue(std::move(str));
      return true;
    }
    if (c == 't' || c == 'f') return boolean(out, err);
    if (c == 'n') return null(out, err);
    return number(out, err);
  }

  bool literal(const char* text, std::string* err) {
    const size_t n = std::strlen(text);
    if (pos_ + n > s_.size() || std::memcmp(s_.data() + pos_, text, n) != 0) {
      return fail(err, std::string("invalid literal, expected '") + text + "'");
    }
    pos_ += n;
    return true;
  }

  bool boolean(JsonValue* out, std::string* err) {
    if (s_[pos_] == 't') {
      if (!literal("true", err)) return false;
      *out = JsonValue(true);
    } else {
      if (!literal("false", err)) return false;
      *out = JsonValue(false);
    }
    return true;
  }

  bool null(JsonValue* out, std::string* err) {
    if (!literal("null", err)) return false;
    *out = JsonValue();
    return true;
  }

  bool number(JsonValue* out, std::string* err) {
    const size_t start = pos_;
    if (pos_ < s_.size() && (s_[pos_] == '-' || s_[pos_] == '+')) ++pos_;
    bool digits = false;
    while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') { ++pos_; digits = true; }
    if (!digits) return fail(err, "malformed number");
    if (pos_ < s_.size() && s_[pos_] == '.') {
      ++pos_;
      bool frac = false;
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') { ++pos_; frac = true; }
      if (!frac) return fail(err, "malformed number fraction");
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '-' || s_[pos_] == '+')) ++pos_;
      bool exp = false;
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') { ++pos_; exp = true; }
      if (!exp) return fail(err, "malformed number exponent");
    }
    const std::string token = s_.substr(start, pos_ - start);
    errno = 0;
    char* endp = nullptr;
    const double d = std::strtod(token.c_str(), &endp);
    if (endp == token.c_str()) return fail(err, "unparsable number");
    *out = JsonValue(d);
    return true;
  }

  bool hex4(uint32_t* out, std::string* err) {
    if (pos_ + 4 > s_.size()) return fail(err, "truncated \\u escape");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = s_[pos_ + i];
      uint32_t d = 0;
      if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
      else return fail(err, "invalid hex digit in \\u escape");
      v = (v << 4) | d;
    }
    pos_ += 4;
    *out = v;
    return true;
  }

  bool string(std::string* out, std::string* err) {
    if (pos_ >= s_.size() || s_[pos_] != '"') return fail(err, "expected '\"'");
    ++pos_;
    out->clear();
    while (true) {
      if (pos_ >= s_.size()) return fail(err, "unterminated string");
      const unsigned char c = static_cast<unsigned char>(s_[pos_]);
      if (c == '"') { ++pos_; return true; }
      if (c == '\\') {
        ++pos_;
        if (pos_ >= s_.size()) return fail(err, "unterminated escape");
        const char e = s_[pos_++];
        switch (e) {
          case '"': out->push_back('"'); break;
          case '\\': out->push_back('\\'); break;
          case '/': out->push_back('/'); break;
          case 'b': out->push_back('\b'); break;
          case 'f': out->push_back('\f'); break;
          case 'n': out->push_back('\n'); break;
          case 'r': out->push_back('\r'); break;
          case 't': out->push_back('\t'); break;
          case 'u': {
            uint32_t cp = 0;
            if (!hex4(&cp, err)) return false;
            if (cp >= 0xD800 && cp <= 0xDBFF) {
              if (pos_ + 1 < s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                pos_ += 2;
                uint32_t lo = 0;
                if (!hex4(&lo, err)) return false;
                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                  cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                } else {
                  append_utf8(out, 0xFFFD);
                  cp = lo;
                }
              } else {
                cp = 0xFFFD;
              }
            } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
              cp = 0xFFFD;
            }
            append_utf8(out, cp);
            break;
          }
          default: return fail(err, "invalid escape character");
        }
        continue;
      }
      if (c < 0x20) return fail(err, "unescaped control character in string");
      out->push_back(static_cast<char>(c));
      ++pos_;
    }
  }

  bool array(JsonValue* out, std::string* err) {
    ++pos_;  // '['
    *out = JsonValue::make_array();
    ++depth_;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; --depth_; return true; }
    while (true) {
      skip_ws();
      JsonValue element;
      if (!value(&element, err)) { --depth_; return false; }
      out->mutable_array().push_back(std::move(element));
      skip_ws();
      if (pos_ >= s_.size()) { --depth_; return fail(err, "unterminated array"); }
      if (s_[pos_] == ',') { ++pos_; continue; }
      if (s_[pos_] == ']') { ++pos_; --depth_; return true; }
      --depth_;
      return fail(err, "expected ',' or ']' in array");
    }
  }

  bool object(JsonValue* out, std::string* err) {
    ++pos_;  // '{'
    *out = JsonValue::make_object();
    ++depth_;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; --depth_; return true; }
    while (true) {
      skip_ws();
      std::string key;
      if (!string(&key, err)) { --depth_; return false; }
      skip_ws();
      if (pos_ >= s_.size() || s_[pos_] != ':') { --depth_; return fail(err, "expected ':'"); }
      ++pos_;
      skip_ws();
      JsonValue element;
      if (!value(&element, err)) { --depth_; return false; }
      out->set(key, std::move(element));
      skip_ws();
      if (pos_ >= s_.size()) { --depth_; return fail(err, "unterminated object"); }
      if (s_[pos_] == ',') { ++pos_; continue; }
      if (s_[pos_] == '}') { ++pos_; --depth_; return true; }
      --depth_;
      return fail(err, "expected ',' or '}' in object");
    }
  }

  const std::string& s_;
  size_t pos_ = 0;
  int depth_ = 0;
};

void dump_string(const std::string& in, std::string* out) {
  out->push_back('"');
  json_escape_into(in, out);
  out->push_back('"');
}

void dump_number(double d, std::string* out) {
  if (!std::isfinite(d)) {
    out->append("null");
    return;
  }
  double integral = 0.0;
  if (std::modf(d, &integral) == 0.0 && std::fabs(d) < 1e15) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(d));
    out->append(buf);
    return;
  }
  char buf[40];
  std::snprintf(buf, sizeof(buf), "%.17g", d);
  out->append(buf);
}

void indent_to(std::string* out, int indent, int depth) {
  if (indent < 0) return;
  out->push_back('\n');
  out->append(static_cast<size_t>(indent * depth), ' ');
}
}  // namespace

bool JsonValue::as_bool(bool fallback) const {
  if (type_ == Type::kBool) return bool_;
  if (type_ == Type::kNumber) return number_ != 0.0;
  return fallback;
}

double JsonValue::as_number(double fallback) const {
  if (type_ == Type::kNumber) return number_;
  if (type_ == Type::kBool) return bool_ ? 1.0 : 0.0;
  return fallback;
}

int64_t JsonValue::as_int(int64_t fallback) const {
  if (type_ != Type::kNumber) return fallback;
  return static_cast<int64_t>(number_);
}

const std::string& JsonValue::as_string() const {
  return type_ == Type::kString ? string_ : kEmptyString;
}

const std::vector<JsonValue>& JsonValue::as_array() const {
  return type_ == Type::kArray ? array_ : kEmptyArray;
}

std::vector<JsonValue>& JsonValue::mutable_array() {
  if (type_ != Type::kArray) {
    type_ = Type::kArray;
    array_.clear();
  }
  return array_;
}

const JsonValue* JsonValue::find(const std::string& key) const {
  if (type_ != Type::kObject) return nullptr;
  for (const auto& kv : object_) {
    if (kv.first == key) return &kv.second;
  }
  return nullptr;
}

JsonValue* JsonValue::find(const std::string& key) {
  if (type_ != Type::kObject) return nullptr;
  for (auto& kv : object_) {
    if (kv.first == key) return &kv.second;
  }
  return nullptr;
}

void JsonValue::set(const std::string& key, JsonValue value) {
  if (type_ != Type::kObject) {
    type_ = Type::kObject;
    object_.clear();
  }
  for (auto& kv : object_) {
    if (kv.first == key) {
      kv.second = std::move(value);
      return;
    }
  }
  object_.emplace_back(key, std::move(value));
}

void json_escape_into(const std::string& raw, std::string* out) {
  for (size_t i = 0; i < raw.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(raw[i]);
    switch (c) {
      case '"': out->append("\\\""); break;
      case '\\': out->append("\\\\"); break;
      case '\b': out->append("\\b"); break;
      case '\f': out->append("\\f"); break;
      case '\n': out->append("\\n"); break;
      case '\r': out->append("\\r"); break;
      case '\t': out->append("\\t"); break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out->append(buf);
        } else {
          out->push_back(static_cast<char>(c));
        }
    }
  }
}

std::string json_escape(const std::string& raw) {
  std::string out;
  json_escape_into(raw, &out);
  return out;
}

void JsonValue::dump_to(std::string* out, int indent, int depth) const {
  switch (type_) {
    case Type::kNull: out->append("null"); break;
    case Type::kBool: out->append(bool_ ? "true" : "false"); break;
    case Type::kNumber: dump_number(number_, out); break;
    case Type::kString: dump_string(string_, out); break;
    case Type::kArray: {
      if (array_.empty()) { out->append("[]"); break; }
      out->push_back('[');
      for (size_t i = 0; i < array_.size(); ++i) {
        if (i) out->push_back(',');
        indent_to(out, indent, depth + 1);
        array_[i].dump_to(out, indent, depth + 1);
      }
      indent_to(out, indent, depth);
      out->push_back(']');
      break;
    }
    case Type::kObject: {
      if (object_.empty()) { out->append("{}"); break; }
      out->push_back('{');
      for (size_t i = 0; i < object_.size(); ++i) {
        if (i) out->push_back(',');
        indent_to(out, indent, depth + 1);
        dump_string(object_[i].first, out);
        out->push_back(':');
        if (indent >= 0) out->push_back(' ');
        object_[i].second.dump_to(out, indent, depth + 1);
      }
      indent_to(out, indent, depth);
      out->push_back('}');
      break;
    }
  }
}

std::string JsonValue::dump(int indent) const {
  std::string out;
  dump_to(&out, indent, 0);
  return out;
}

bool JsonValue::parse(const std::string& text, JsonValue* out, std::string* err) {
  Parser parser(text);
  return parser.parse(out, err);
}

}  // namespace metainfer
