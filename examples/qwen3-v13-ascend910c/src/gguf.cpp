#include "metainfer/gguf.hpp"

#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>

#include "metainfer/json.hpp"
#include "metainfer/status.hpp"

namespace metainfer {

namespace {

uint16_t read_u16(const unsigned char* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}
uint32_t read_u32(const unsigned char* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
uint64_t read_u64(const unsigned char* p) {
  uint64_t v = 0;
  for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
  return v;
}
int16_t as_i16(uint16_t v) { int16_t x; std::memcpy(&x, &v, 2); return x; }
int32_t as_i32(uint32_t v) { int32_t x; std::memcpy(&x, &v, 4); return x; }
int64_t as_i64(uint64_t v) { int64_t x; std::memcpy(&x, &v, 8); return x; }
float as_f32(uint32_t v) { float x; std::memcpy(&x, &v, 4); return x; }
double as_f64(uint64_t v) { double x; std::memcpy(&x, &v, 8); return x; }

// Streaming reader over the GGUF file with a bounded in-memory window.
class Reader {
 public:
  Reader(int fd, uint64_t file_size) : fd_(fd), file_size_(file_size) {}

  bool need(size_t n, std::string* err) {
    if (n > kWindow) return set_error(err, "gguf read request larger than window");
    if (pos_ + n > file_size_) {
      return set_error(err, "gguf truncated: need " + std::to_string(n) +
                                " bytes at " + std::to_string(pos_) +
                                ", file size " + std::to_string(file_size_));
    }
    if (buf_valid_ && pos_ >= buf_start_ && pos_ + n <= buf_start_ + buf_len_) {
      return true;
    }
    buf_start_ = pos_;
    uint64_t avail = file_size_ - pos_;
    buf_len_ = static_cast<size_t>(avail < kWindow ? avail : kWindow);
    ssize_t got = ::pread(fd_, buf_, buf_len_, static_cast<off_t>(pos_));
    if (got < 0 || static_cast<uint64_t>(got) != buf_len_) {
      return set_error(err, std::string("gguf pread failed: ") + std::strerror(errno));
    }
    buf_valid_ = true;
    return true;
  }

  const unsigned char* ptr() const { return buf_ + (pos_ - buf_start_); }

  bool skip(uint64_t n, std::string* err) {
    if (n > file_size_ || pos_ + n > file_size_) {
      return set_error(err, "gguf skip past end of file");
    }
    pos_ += n;
    if (!(buf_valid_ && pos_ >= buf_start_ && pos_ <= buf_start_ + buf_len_)) buf_valid_ = false;
    return true;
  }

  bool u8(uint8_t* out, std::string* err) {
    if (!need(1, err)) return false;
    *out = ptr()[0];
    pos_ += 1;
    return true;
  }
  bool u16(uint16_t* out, std::string* err) {
    if (!need(2, err)) return false;
    *out = read_u16(ptr());
    pos_ += 2;
    return true;
  }
  bool u32(uint32_t* out, std::string* err) {
    if (!need(4, err)) return false;
    *out = read_u32(ptr());
    pos_ += 4;
    return true;
  }
  bool u64(uint64_t* out, std::string* err) {
    if (!need(8, err)) return false;
    *out = read_u64(ptr());
    pos_ += 8;
    return true;
  }
  bool str(std::string* out, std::string* err) {
    uint64_t len = 0;
    if (!u64(&len, err)) return false;
    if (len > kMaxString) return set_error(err, "gguf string length implausible");
    if (pos_ + len > file_size_) return set_error(err, "gguf string past end of file");
    out->clear();
    uint64_t done = 0;
    while (done < len) {
      const size_t chunk = static_cast<size_t>(
          (len - done) < kWindow ? (len - done) : kWindow);
      if (!need(chunk, err)) return false;
      out->append(reinterpret_cast<const char*>(ptr()), chunk);
      pos_ += chunk;
      done += chunk;
    }
    return true;
  }

  uint64_t pos() const { return pos_; }

 private:
  static constexpr size_t kWindow = 1u << 20;
  static constexpr uint64_t kMaxString = 1ull << 24;
  int fd_;
  uint64_t file_size_;
  uint64_t pos_ = 0;
  uint64_t buf_start_ = 0;
  size_t buf_len_ = 0;
  bool buf_valid_ = false;
  unsigned char buf_[kWindow];
};

bool read_value(Reader* r, GgufValueType type, GgufValue* out, std::string* err) {
  out->type = type;
  switch (type) {
    case GgufValueType::kUInt8: {
      uint8_t v = 0;
      if (!r->u8(&v, err)) return false;
      out->i = v;
      return true;
    }
    case GgufValueType::kInt8: {
      uint8_t v = 0;
      if (!r->u8(&v, err)) return false;
      out->i = static_cast<int8_t>(v);
      return true;
    }
    case GgufValueType::kUInt16: {
      uint16_t v = 0;
      if (!r->u16(&v, err)) return false;
      out->i = v;
      return true;
    }
    case GgufValueType::kInt16: {
      uint16_t v = 0;
      if (!r->u16(&v, err)) return false;
      out->i = as_i16(v);
      return true;
    }
    case GgufValueType::kUInt32: {
      uint32_t v = 0;
      if (!r->u32(&v, err)) return false;
      out->i = v;
      return true;
    }
    case GgufValueType::kInt32: {
      uint32_t v = 0;
      if (!r->u32(&v, err)) return false;
      out->i = as_i32(v);
      return true;
    }
    case GgufValueType::kFloat32: {
      uint32_t v = 0;
      if (!r->u32(&v, err)) return false;
      out->f = as_f32(v);
      return true;
    }
    case GgufValueType::kBool: {
      uint8_t v = 0;
      if (!r->u8(&v, err)) return false;
      out->b = (v != 0);
      out->i = v;
      return true;
    }
    case GgufValueType::kString: return r->str(&out->s, err);
    case GgufValueType::kUInt64: {
      uint64_t v = 0;
      if (!r->u64(&v, err)) return false;
      out->i = static_cast<int64_t>(v);
      return true;
    }
    case GgufValueType::kInt64: {
      uint64_t v = 0;
      if (!r->u64(&v, err)) return false;
      out->i = as_i64(v);
      return true;
    }
    case GgufValueType::kFloat64: {
      uint64_t v = 0;
      if (!r->u64(&v, err)) return false;
      out->f = as_f64(v);
      return true;
    }
    case GgufValueType::kArray: {
      uint32_t et = 0;
      if (!r->u32(&et, err)) return false;
      if (et > 12) return set_error(err, "gguf array element type out of range");
      uint64_t len = 0;
      if (!r->u64(&len, err)) return false;
      if (len > (1ull << 24)) return set_error(err, "gguf array length implausible");
      out->elem_type = static_cast<GgufValueType>(et);
      out->arr.resize(static_cast<size_t>(len));
      for (uint64_t i = 0; i < len; ++i) {
        if (!read_value(r, out->elem_type, &out->arr[static_cast<size_t>(i)], err)) return false;
      }
      return true;
    }
  }
  return set_error(err, "unknown gguf value type");
}

}  // namespace

const char* ggml_type_name(GgmlType t) {
  switch (t) {
    case GgmlType::kF32: return "F32";
    case GgmlType::kF16: return "F16";
    case GgmlType::kQ8_0: return "Q8_0";
    default: return "UNKNOWN";
  }
}

size_t ggml_type_size(GgmlType t) {
  switch (t) {
    case GgmlType::kF32: return 4;
    case GgmlType::kF16: return 2;
    default: return 0;
  }
}

std::optional<uint64_t> checked_add(uint64_t left, uint64_t right) {
  if (right > std::numeric_limits<uint64_t>::max() - left) return std::nullopt;
  return left + right;
}

std::optional<uint64_t> align_up(uint64_t value, uint64_t alignment) {
  if (alignment == 0) return std::nullopt;
  const uint64_t remainder = value % alignment;
  if (remainder == 0) return value;
  return checked_add(value, alignment - remainder);
}

std::optional<FileRange> tensor_file_range(uint64_t tensor_info_end,
                                           uint64_t general_alignment,
                                           uint64_t relative_tensor_offset,
                                           uint64_t tensor_bytes,
                                           uint64_t file_bytes) {
  const auto data_base = align_up(tensor_info_end, general_alignment);
  if (!data_base) return std::nullopt;
  const auto absolute = checked_add(*data_base, relative_tensor_offset);
  if (!absolute || *absolute > file_bytes || tensor_bytes > file_bytes - *absolute) {
    return std::nullopt;
  }
  return FileRange{*absolute, tensor_bytes};
}

GgufFile::~GgufFile() { close(); }

void GgufFile::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

bool GgufFile::open(const std::string& path, std::string* err) {
  close();
  metadata_.clear();
  tensors_.clear();
  index_.clear();
  path_ = path;

  fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd_ < 0) {
    return set_error(err, "cannot open GGUF file '" + path + "': " + std::strerror(errno));
  }
  struct stat st {};
  if (::fstat(fd_, &st) != 0) {
    return set_error(err, "cannot stat GGUF file '" + path + "': " + std::strerror(errno));
  }
  if (!S_ISREG(st.st_mode)) {
    return set_error(err, "GGUF path is not a regular file: " + path);
  }
  file_size_ = static_cast<uint64_t>(st.st_size);

  Reader r(fd_, file_size_);
  uint32_t magic = 0;
  if (!r.u32(&magic, err)) return false;
  // "GGUF" little-endian on disk.
  if (magic != 0x46554747u) {
    return set_error(err, "not a GGUF file (bad magic): " + path);
  }
  uint32_t version = 0;
  if (!r.u32(&version, err)) return false;
  if (version != 2 && version != 3) {
    return set_error(err, "unsupported GGUF version " + std::to_string(version));
  }
  version_ = version;

  uint64_t n_tensors = 0, n_kv = 0;
  if (!r.u64(&n_tensors, err)) return false;
  if (!r.u64(&n_kv, err)) return false;
  if (n_tensors > (1ull << 20) || n_kv > (1ull << 20)) {
    return set_error(err, "implausible GGUF header counts");
  }
  n_kv_ = n_kv;

  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string key;
    if (!r.str(&key, err)) return false;
    uint32_t vt = 0;
    if (!r.u32(&vt, err)) return false;
    if (vt > 12) return set_error(err, "gguf metadata value type out of range for key " + key);
    GgufValue value;
    if (!read_value(&r, static_cast<GgufValueType>(vt), &value, err)) return false;
    metadata_[key] = std::move(value);
  }
  kv_end_ = r.pos();

  const auto align_it = metadata_.find("general.alignment");
  if (align_it != metadata_.end()) {
    const int64_t a = align_it->second.i;
    if (a <= 0 || a > (1 << 20)) {
      return set_error(err, "general.alignment implausible: " + std::to_string(a));
    }
    alignment_ = static_cast<uint32_t>(a);
  } else {
    alignment_ = static_cast<uint32_t>(kDefaultGgufAlignment);
  }

  tensors_.resize(static_cast<size_t>(n_tensors));
  sum_tensor_bytes_ = 0;
  for (uint64_t i = 0; i < n_tensors; ++i) {
    GgufTensorInfo& t = tensors_[static_cast<size_t>(i)];
    if (!r.str(&t.name, err)) return false;
    uint32_t nd = 0;
    if (!r.u32(&nd, err)) return false;
    if (nd == 0 || nd > 8) return set_error(err, "tensor " + t.name + " has bad n_dims");
    t.dims.resize(nd);
    uint64_t numel = 1;
    for (uint32_t d = 0; d < nd; ++d) {
      uint64_t v = 0;
      if (!r.u64(&v, err)) return false;
      if (v == 0) return set_error(err, "tensor " + t.name + " has a zero dimension");
      t.dims[d] = v;
      numel *= v;
    }
    uint32_t ty = 0;
    if (!r.u32(&ty, err)) return false;
    if (ty != 0 && ty != 1 && ty != 8) {
      return set_error(err, "tensor " + t.name + " has unsupported ggml type " +
                                std::to_string(ty) + " (weight_format=f16_gguf expects F32/F16)");
    }
    t.type = static_cast<GgmlType>(static_cast<int32_t>(ty));
    uint64_t off = 0;
    if (!r.u64(&off, err)) return false;
    t.offset = off;

    const size_t esz = ggml_type_size(t.type);
    if (esz == 0) {
      return set_error(err, "tensor " + t.name +
                                " uses a quantised type which is rejected for weight_format=f16_gguf");
    }
    t.nbytes = numel * esz;
    t.logical.assign(t.dims.rbegin(), t.dims.rend());

    index_[t.name] = static_cast<size_t>(i);
    const auto sum = checked_add(sum_tensor_bytes_, t.nbytes);
    if (!sum) return set_error(err, "tensor byte total overflow");
    sum_tensor_bytes_ = *sum;
  }
  tensor_info_end_ = r.pos();

  const auto data_base = align_up(tensor_info_end_, alignment_);
  if (!data_base) return set_error(err, "data_offset alignment overflow");
  data_offset_ = *data_base;

  for (GgufTensorInfo& t : tensors_) {
    const auto range = tensor_file_range(tensor_info_end_, alignment_, t.offset, t.nbytes,
                                         file_size_);
    if (!range) {
      return set_error(err, "tensor " + t.name + " range outside file (offset=" +
                                std::to_string(t.offset) + ", nbytes=" + std::to_string(t.nbytes) +
                                ", data_offset=" + std::to_string(data_offset_) +
                                ", file_size=" + std::to_string(file_size_) + ")");
    }
    t.file_offset = range->offset;
    t.file_end = range->offset + range->size;
  }

  const auto total = checked_add(data_offset_, sum_tensor_bytes_);
  if (!total || *total != file_size_) {
    return set_error(err, "GGUF size invariant violated: data_offset(" +
                              std::to_string(data_offset_) + ") + sum(tensor nbytes)(" +
                              std::to_string(sum_tensor_bytes_) + ") = " +
                              std::to_string(total.value_or(0)) + " != file size (" +
                              std::to_string(file_size_) + ")");
  }
  return true;
}

const GgufTensorInfo* GgufFile::find(const std::string& name) const {
  const auto it = index_.find(name);
  if (it == index_.end()) return nullptr;
  return &tensors_[it->second];
}

bool GgufFile::get_i64(const std::string& k, int64_t* out) const {
  const auto it = metadata_.find(k);
  if (it == metadata_.end()) return false;
  const GgufValue& v = it->second;
  switch (v.type) {
    case GgufValueType::kUInt8: case GgufValueType::kInt8:
    case GgufValueType::kUInt16: case GgufValueType::kInt16:
    case GgufValueType::kUInt32: case GgufValueType::kInt32:
    case GgufValueType::kUInt64: case GgufValueType::kInt64:
      *out = v.i;
      return true;
    default: return false;
  }
}

bool GgufFile::get_i32(const std::string& k, int32_t* out) const {
  int64_t v = 0;
  if (!get_i64(k, &v)) return false;
  if (v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max()) return false;
  *out = static_cast<int32_t>(v);
  return true;
}

bool GgufFile::get_f32(const std::string& k, float* out) const {
  const auto it = metadata_.find(k);
  if (it == metadata_.end()) return false;
  const GgufValue& v = it->second;
  if (v.type == GgufValueType::kFloat32 || v.type == GgufValueType::kFloat64) {
    *out = static_cast<float>(v.f);
    return true;
  }
  return false;
}

bool GgufFile::get_str(const std::string& k, std::string* out) const {
  const auto it = metadata_.find(k);
  if (it == metadata_.end() || it->second.type != GgufValueType::kString) return false;
  *out = it->second.s;
  return true;
}

bool GgufFile::get_bool(const std::string& k, bool* out) const {
  const auto it = metadata_.find(k);
  if (it == metadata_.end()) return false;
  if (it->second.type != GgufValueType::kBool) return false;
  *out = it->second.b;
  return true;
}

bool GgufFile::get_str_array(const std::string& k, std::vector<std::string>* out) const {
  const auto it = metadata_.find(k);
  if (it == metadata_.end() || it->second.type != GgufValueType::kArray) return false;
  if (it->second.elem_type != GgufValueType::kString) return false;
  out->clear();
  out->reserve(it->second.arr.size());
  for (const GgufValue& v : it->second.arr) out->push_back(v.s);
  return true;
}

bool GgufFile::get_i32_array(const std::string& k, std::vector<int32_t>* out) const {
  const auto it = metadata_.find(k);
  if (it == metadata_.end() || it->second.type != GgufValueType::kArray) return false;
  out->clear();
  out->reserve(it->second.arr.size());
  for (const GgufValue& v : it->second.arr) {
    switch (v.type) {
      case GgufValueType::kUInt8: case GgufValueType::kInt8:
      case GgufValueType::kUInt16: case GgufValueType::kInt16:
      case GgufValueType::kUInt32: case GgufValueType::kInt32:
      case GgufValueType::kUInt64: case GgufValueType::kInt64:
        out->push_back(static_cast<int32_t>(v.i));
        break;
      default: return false;
    }
  }
  return true;
}

bool GgufFile::read_bytes(const GgufTensorInfo& t, uint64_t skip_bytes, void* dst,
                          size_t n, std::string* err) const {
  if (fd_ < 0) return set_error(err, "gguf file is not open");
  const auto start = checked_add(t.file_offset, skip_bytes);
  if (!start) return set_error(err, "tensor read offset overflow: " + t.name);
  if (n > t.nbytes || skip_bytes > t.nbytes - n) {
    return set_error(err, "tensor read range out of bounds: " + t.name);
  }
  unsigned char* out = static_cast<unsigned char*>(dst);
  size_t done = 0;
  while (done < n) {
    ssize_t got = ::pread(fd_, out + done, n - done,
                          static_cast<off_t>(*start + static_cast<off_t>(done)));
    if (got < 0) {
      if (errno == EINTR) continue;
      return set_error(err, "pread failed for tensor " + t.name + ": " + std::strerror(errno));
    }
    if (got == 0) return set_error(err, "unexpected EOF reading tensor " + t.name);
    done += static_cast<size_t>(got);
  }
  return true;
}

bool GgufFile::read_tensor(const GgufTensorInfo& t, void* dst, std::string* err) const {
  return read_bytes(t, 0, dst, static_cast<size_t>(t.nbytes), err);
}

std::string GgufFile::summary_json() const {
  JsonValue root = JsonValue::make_object();
  root.set("path", JsonValue(path_));
  root.set("file_size", JsonValue(static_cast<int64_t>(file_size_)));
  root.set("version", JsonValue(static_cast<int64_t>(version_)));
  root.set("n_tensors", JsonValue(static_cast<int64_t>(tensors_.size())));
  root.set("n_kv", JsonValue(static_cast<int64_t>(n_kv_)));
  root.set("kv_end", JsonValue(static_cast<int64_t>(kv_end_)));
  root.set("tensor_info_end", JsonValue(static_cast<int64_t>(tensor_info_end_)));
  root.set("alignment", JsonValue(static_cast<int64_t>(alignment_)));
  root.set("data_offset", JsonValue(static_cast<int64_t>(data_offset_)));
  root.set("sum_nbytes", JsonValue(static_cast<int64_t>(sum_tensor_bytes_)));

  JsonValue md = JsonValue::make_object();
  for (const auto& kv : metadata_) {
    const GgufValue& v = kv.second;
    switch (v.type) {
      case GgufValueType::kString: md.set(kv.first, JsonValue(v.s)); break;
      case GgufValueType::kBool: md.set(kv.first, JsonValue(v.b)); break;
      case GgufValueType::kFloat32: case GgufValueType::kFloat64:
        md.set(kv.first, JsonValue(v.f)); break;
      case GgufValueType::kArray: {
        JsonValue arr = JsonValue::make_array();
        arr.mutable_array().push_back(JsonValue("array"));
        arr.mutable_array().push_back(JsonValue(static_cast<int64_t>(v.arr.size())));
        md.set(kv.first, arr);
        break;
      }
      default: md.set(kv.first, JsonValue(v.i)); break;
    }
  }
  root.set("metadata", md);

  JsonValue tensors = JsonValue::make_array();
  for (const GgufTensorInfo& t : tensors_) {
    JsonValue tv = JsonValue::make_object();
    tv.set("name", JsonValue(t.name));
    JsonValue shape = JsonValue::make_array();
    for (int64_t d : t.logical) shape.mutable_array().push_back(JsonValue(d));
    tv.set("logical_shape", shape);
    tv.set("dtype", JsonValue(std::string(ggml_type_name(t.type))));
    tv.set("rel_offset", JsonValue(static_cast<int64_t>(t.offset)));
    tv.set("file_offset", JsonValue(static_cast<int64_t>(t.file_offset)));
    tv.set("nbytes", JsonValue(static_cast<int64_t>(t.nbytes)));
    tensors.mutable_array().push_back(std::move(tv));
  }
  root.set("tensors", tensors);
  return root.dump(2);
}

}  // namespace metainfer
