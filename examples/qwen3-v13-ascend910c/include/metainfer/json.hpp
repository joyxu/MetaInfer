#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace metainfer {

// Small self-contained JSON value / parser / serializer.  No third-party
// dependency; supports object, array, string, number, bool, null and the
// escapes \" \\ \/ \b \f \n \r \t \uXXXX (including surrogate pairs).
class JsonValue {
 public:
  enum class Type { kNull, kBool, kNumber, kString, kArray, kObject };

  JsonValue() : type_(Type::kNull) {}
  explicit JsonValue(bool b) : type_(Type::kBool), bool_(b) {}
  explicit JsonValue(double d) : type_(Type::kNumber), number_(d) {}
  explicit JsonValue(int64_t i) : type_(Type::kNumber), number_(static_cast<double>(i)) {}
  explicit JsonValue(int32_t i) : type_(Type::kNumber), number_(static_cast<double>(i)) {}
  explicit JsonValue(std::string s) : type_(Type::kString), string_(std::move(s)) {}

  static JsonValue make_array() { JsonValue v; v.type_ = Type::kArray; return v; }
  static JsonValue make_object() { JsonValue v; v.type_ = Type::kObject; return v; }

  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::kNull; }
  bool is_bool() const { return type_ == Type::kBool; }
  bool is_number() const { return type_ == Type::kNumber; }
  bool is_string() const { return type_ == Type::kString; }
  bool is_array() const { return type_ == Type::kArray; }
  bool is_object() const { return type_ == Type::kObject; }

  bool as_bool(bool fallback = false) const;
  double as_number(double fallback = 0.0) const;
  int64_t as_int(int64_t fallback = 0) const;
  const std::string& as_string() const;
  const std::vector<JsonValue>& as_array() const;
  std::vector<JsonValue>& mutable_array();

  // Object access.  Returns nullptr when the key is absent or `this` is not an
  // object.
  const JsonValue* find(const std::string& key) const;
  JsonValue* find(const std::string& key);
  void set(const std::string& key, JsonValue value);
  const std::vector<std::pair<std::string, JsonValue>>& items() const { return object_; }

  std::string dump(int indent = -1) const;
  static bool parse(const std::string& text, JsonValue* out, std::string* err);

 private:
  void dump_to(std::string* out, int indent, int depth) const;

  Type type_ = Type::kNull;
  bool bool_ = false;
  double number_ = 0.0;
  std::string string_;
  std::vector<JsonValue> array_;
  std::vector<std::pair<std::string, JsonValue>> object_;
};

// Escapes `raw` (without the surrounding quotes) into `out`.
void json_escape_into(const std::string& raw, std::string* out);
std::string json_escape(const std::string& raw);

}  // namespace metainfer
