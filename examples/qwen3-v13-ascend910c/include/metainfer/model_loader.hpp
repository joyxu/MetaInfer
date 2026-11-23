#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "metainfer/ascend_device.hpp"
#include "metainfer/gguf.hpp"
#include "metainfer/qwen3_config.hpp"
#include "metainfer/status.hpp"
#include "metainfer/tokenizer.hpp"

namespace metainfer {

// Owns every device weight buffer for Qwen3-1.7B plus the validated config
// and the tokenizer metadata read from the same GGUF file.
//
// Loading contract (plan.md W4, test_spec G3):
//   data_offset = align_up(tensor_info_end, general.alignment|32) = 5951584
//   every tensor is read at data_offset + tensor.offset (range-checked)
//   data_offset + sum(nbytes) == file_size  (hard assert inside GgufFile)
//   verify_known_tensors() (gate G1) must pass before ANY forward runs; it
//   compares device-read values against the measured fingerprints and proves
//   the wrong base 5933280 (all-finite garbage) is rejected.

struct DeviceTensor {
  DeviceBuffer buffer;
  std::vector<int64_t> shape;   // logical row-major [N, K] (or [n] for 1-D)
  aclDataType dtype = ACL_FLOAT;
  GgmlType src_type = GgmlType::kF32;
  size_t bytes = 0;

  void* ptr() const { return buffer.ptr(); }
  int64_t numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }
  // For lm_head aliasing: non-owning view of another tensor's storage.
  void* alias_ptr = nullptr;
  void* data() const { return alias_ptr != nullptr ? alias_ptr : buffer.ptr(); }
  // Typed view of `data()` (honours the lm_head alias), mirroring
  // DeviceBuffer::as<T>() so call sites can write `t.as<float>()`.
  template <typename T>
  T* as() const {
    return static_cast<T*>(data());
  }
};

struct Qwen3LayerWeights {
  DeviceTensor attn_norm;  // [H] F32
  DeviceTensor q_proj;     // [Nq*D, H] F16  (alias view into qkv_proj, offset 0)
  DeviceTensor k_proj;     // [Nkv*D, H] F16 (alias view into qkv_proj, offset Q*H)
  DeviceTensor v_proj;     // [Nkv*D, H] F16 (alias view into qkv_proj, offset (Q+KV)*H)
  DeviceTensor o_proj;     // [H, Nq*D] F16
  DeviceTensor q_norm;     // [D] F32
  DeviceTensor k_norm;     // [D] F32
  DeviceTensor ffn_norm;   // [H] F32
  DeviceTensor gate_proj;  // [I, H] F16   (alias view into gate_up_proj, offset 0)
  DeviceTensor up_proj;    // [I, H] F16   (alias view into gate_up_proj, offset I*H)
  DeviceTensor down_proj;  // [H, I] F16
  // Iteration-9 W2 fused projection weights.  Built once at load time by
  // concatenating the GGUF rows in the contract order (qwen3_1.7b_contract.md
  // §4): qkv = concat(Q,K,V,dim=0) [Q+2*KV, H] = [4096, 2048] F16 and
  // gate_up = concat(gate,up,dim=0) [2I, H] = [12288, 2048] F16.  q/k/v and
  // gate/up above are non-owning alias_ptr views into these; device_weight_bytes
  // is unchanged (the fused buffer holds exactly the same rows, no duplication).
  DeviceTensor qkv_proj;     // [Q+2*KV, H] F16, rows Q|K|V
  DeviceTensor gate_up_proj; // [2I, H] F16, rows gate|up
  // Iteration-10 P0.5 DERIVED buffer (never a mutation of loaded weight bytes):
  // q_norm_scaled[d] = q_norm[d] / sqrt(head_dim), fp32 [D].  Feeding this to
  // the per-head q RMSNorm applies the 1/sqrt(D) attention scale for free, so
  // the per-layer mul_scale launch disappears.  Reported as
  // derived_weight_bytes, NOT inside device_weight_bytes (frozen 3441397760).
  DeviceTensor q_norm_scaled;
};

struct Qwen3Weights {
  DeviceTensor token_embd;  // [V, H] F16
  DeviceTensor output_norm; // [H] F32
  std::vector<Qwen3LayerWeights> layers;  // 28
  // lm_head aliases token_embd (tie_word_embeddings=true, byte-identity of
  // output.weight verified before aliasing).
  const DeviceTensor* lm_head = nullptr;
  bool lm_head_aliased = false;
};

struct ModelLoadReport {
  uint64_t file_size = 0;
  uint64_t tensor_info_end = 0;
  uint64_t kv_end = 0;
  uint64_t data_offset = 0;
  uint32_t alignment = 32;
  uint64_t sum_tensor_bytes = 0;
  uint64_t n_tensors = 0;
  uint64_t n_kv = 0;
  int64_t device_weight_bytes = 0;
  // Iteration-10 P0.5: bytes of DERIVED device buffers (the scaled q gammas).
  // Kept out of device_weight_bytes so the frozen G3 value stays exact.
  int64_t derived_weight_bytes = 0;
};

class Qwen3GgufModel {
 public:
  Qwen3GgufModel() = default;
  ~Qwen3GgufModel() = default;
  Qwen3GgufModel(const Qwen3GgufModel&) = delete;
  Qwen3GgufModel& operator=(const Qwen3GgufModel&) = delete;

  // Parse + validate metadata + fingerprint gate + host staging -> device.
  bool load(const std::string& path, std::string* err);
  bool verify_known_tensors(std::string* err);  // gate G1

  const Qwen3Config& config() const { return config_; }
  const Qwen3Weights& weights() const { return weights_; }
  const GgufFile& gguf() const { return gguf_; }
  const ModelLoadReport& report() const { return report_; }
  const TokenizerData& tokenizer_data() const { return tok_data_; }

  std::string load_report_json() const;   // G3 startup report (stdout)
  std::string fingerprint_report() const; // names, shapes, dtypes, first-4

 private:
  bool validate_metadata(std::string* err);
  bool load_tokenizer_metadata(std::string* err);
  bool materialize(std::string* err);
  bool materialize_matrix(const GgufTensorInfo& t, DeviceTensor* out, std::string* err);
  bool materialize_norm(const GgufTensorInfo& t, DeviceTensor* out, std::string* err);
  // Reads one F16/F32 matrix tensor and returns its rows as host F16 (no upload).
  // Used to build the concatenated qkv / gate_up fused weight buffers.
  bool read_matrix_host_f16(const GgufTensorInfo& t, std::vector<uint16_t>* host_f16,
                            std::string* err);

  GgufFile gguf_;
  std::string gguf_path_;
  Qwen3Config config_;
  Qwen3Weights weights_;
  ModelLoadReport report_;
  TokenizerData tok_data_;
  bool fingerprint_ok_ = false;
};

// Host-side IEEE-754 half -> float (no hardware dependency).
float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);

}  // namespace metainfer
