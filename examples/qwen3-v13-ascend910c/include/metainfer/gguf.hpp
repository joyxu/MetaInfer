#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace metainfer {

enum class GgufValueType : int32_t {
  kUInt8 = 0, kInt8 = 1, kUInt16 = 2, kInt16 = 3, kUInt32 = 4, kInt32 = 5,
  kFloat32 = 6, kBool = 7, kString = 8, kArray = 9, kUInt64 = 10, kInt64 = 11,
  kFloat64 = 12
};

enum class GgmlType : int32_t {
  kF32 = 0,
  kF16 = 1,
  kQ8_0 = 8,
  kUnknown = -1
};

const char* ggml_type_name(GgmlType t);
// Bytes per element for the unquantised types; 0 for unsupported/quantised.
size_t ggml_type_size(GgmlType t);

struct GgufValue {
  GgufValueType type = GgufValueType::kUInt8;
  int64_t i = 0;
  double f = 0.0;
  bool b = false;
  std::string s;
  GgufValueType elem_type = GgufValueType::kUInt8;
  std::vector<GgufValue> arr;
};

struct GgufTensorInfo {
  std::string name;
  std::vector<uint64_t> dims;    // GGML order: dims[0] is the fastest dim
  GgmlType type = GgmlType::kUnknown;
  uint64_t offset = 0;           // RELATIVE to the aligned tensor-data blob
  uint64_t nbytes = 0;
  std::vector<int64_t> logical;  // == reversed(dims)
  uint64_t file_offset = 0;      // checked, absolute
  uint64_t file_end = 0;         // checked, absolute, exclusive

  uint64_t numel() const {
    uint64_t n = 1;
    for (uint64_t d : dims) n *= d;
    return n;
  }
};

struct FileRange {
  uint64_t offset = 0;
  uint64_t size = 0;
};

std::optional<uint64_t> checked_add(uint64_t left, uint64_t right);
std::optional<uint64_t> align_up(uint64_t value, uint64_t alignment);
std::optional<FileRange> tensor_file_range(uint64_t tensor_info_end,
                                           uint64_t general_alignment,
                                           uint64_t relative_tensor_offset,
                                           uint64_t tensor_bytes,
                                           uint64_t file_bytes);

constexpr uint64_t kDefaultGgufAlignment = 32;

class GgufFile {
 public:
  GgufFile() = default;
  ~GgufFile();
  GgufFile(const GgufFile&) = delete;
  GgufFile& operator=(const GgufFile&) = delete;

  bool open(const std::string& path, std::string* err);
  void close();

  const std::map<std::string, GgufValue>& metadata() const { return metadata_; }
  const std::vector<GgufTensorInfo>& tensors() const { return tensors_; }
  const GgufTensorInfo* find(const std::string& name) const;

  uint64_t file_size() const { return file_size_; }
  uint64_t data_offset() const { return data_offset_; }
  uint64_t tensor_info_end() const { return tensor_info_end_; }
  uint64_t kv_end() const { return kv_end_; }
  uint64_t sum_tensor_bytes() const { return sum_tensor_bytes_; }
  uint32_t alignment() const { return alignment_; }
  uint32_t version() const { return version_; }
  uint64_t n_tensors() const { return tensors_.size(); }
  uint64_t n_kv() const { return n_kv_; }

  bool get_i32(const std::string& k, int32_t* out) const;
  bool get_i64(const std::string& k, int64_t* out) const;
  bool get_f32(const std::string& k, float* out) const;
  bool get_str(const std::string& k, std::string* out) const;
  bool get_bool(const std::string& k, bool* out) const;
  bool get_str_array(const std::string& k, std::vector<std::string>* out) const;
  bool get_i32_array(const std::string& k, std::vector<int32_t>* out) const;

  // Reads `n` bytes of tensor `t` at relative element/byte offset `skip_bytes`
  // into `dst`.  Fully range checked against the file size.
  bool read_bytes(const GgufTensorInfo& t, uint64_t skip_bytes, void* dst,
                  size_t n, std::string* err) const;
  bool read_tensor(const GgufTensorInfo& t, void* dst, std::string* err) const;

  std::string summary_json() const;

 private:
  int fd_ = -1;
  std::string path_;
  uint64_t file_size_ = 0;
  uint32_t version_ = 0;
  uint64_t n_kv_ = 0;
  uint64_t tensor_info_end_ = 0;
  uint64_t kv_end_ = 0;
  uint64_t data_offset_ = 0;
  uint64_t sum_tensor_bytes_ = 0;
  uint32_t alignment_ = static_cast<uint32_t>(kDefaultGgufAlignment);
  std::map<std::string, GgufValue> metadata_;
  std::vector<GgufTensorInfo> tensors_;
  std::map<std::string, size_t> index_;
};

}  // namespace metainfer
