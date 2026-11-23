#include "metainfer/model_loader.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "metainfer/json.hpp"

namespace metainfer {

namespace {

// ---------------------------------------------------------------------------
// IEEE-754 binary16 <-> binary32 (host, no hardware dependency).
// ---------------------------------------------------------------------------

constexpr uint64_t kWrongDataBase = 5933280;  // align_up(kv_end=5933267, 32); must be rejected

bool nearly_equal(double a, double b, double tol) {
  if (std::isnan(a) || std::isnan(b)) return false;
  const double diff = std::fabs(a - b);
  if (diff <= tol) return true;
  const double scale = std::max(std::fabs(a), std::fabs(b));
  return diff <= tol * scale;
}

struct Fingerprint {
  const char* tensor;
  bool is_f16;
  std::vector<float> first4;
};

// Measured from the real file at the correct base 5951584 (plan.md failure
// evidence table + test_spec G3).  F16-representable values must match
// exactly; F32 norms within 1e-6.
const Fingerprint kFingerprints[] = {
    {"token_embd.weight", true, {-0.0126953125f, 0.01953125f, 0.01171875f, -0.002822876f}},
    {"blk.0.attn_q_norm.weight", false, {3.953125f, 0.796875f, -0.435546875f, 1.5234375f}},
    {"blk.0.attn_k_norm.weight", false, {1.015625f, 2.65625f, 4.09375f, 1.6640625f}},
    {"blk.0.attn_norm.weight", false, {0.06591796875f, 0.08935546875f, 0.0791015625f, 0.0703125f}},
    {"blk.0.ffn_norm.weight", false, {-0.2490234375f, 0.25f, 0.2216796875f, 0.25390625f}},
    {"output_norm.weight", false, {2.140625f, 1.5703125f, 2.140625f, 2.046875f}},
    {"blk.0.attn_q.weight", true,
     {-0.008056640625f, -0.006866455078125f, -0.006805419921875f, -0.00677490234375f}},
    {"blk.27.ffn_down.weight", true, {-0.06640625f, 0.0065307617f, -0.040283203f, 0.055908203f}},
};

// Values a read at the WRONG base produces for token_embd.weight — all
// finite, which is exactly why the value fingerprint (not finiteness) is the
// gate.  Used as the mandatory negative control.
const float kWrongBaseFirst6[6] = {1375.0f, 822.5f, 0.09985352f, 1399.0f, 1897.0f, 18048.0f};

std::string shape_str(const std::vector<int64_t>& s) {
  std::string out = "[";
  for (size_t i = 0; i < s.size(); ++i) {
    if (i) out += ",";
    out += std::to_string(s[i]);
  }
  return out + "]";
}

}  // namespace

float fp16_to_fp32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t man = h & 0x3FFu;
  uint32_t bits;
  if (exp == 0) {
    if (man == 0) {
      bits = sign;
    } else {
      exp = 127 - 15 + 1;
      while ((man & 0x400u) == 0) {
        man <<= 1;
        --exp;
      }
      man &= 0x3FFu;
      bits = sign | (exp << 23) | (man << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (man << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
  }
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

uint16_t fp32_to_fp16(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t man = bits & 0x7FFFFFu;
  if (exp == 0xFF - 127 + 15) {  // Inf/NaN
    return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x200u : 0u));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);  // overflow -> Inf
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);  // underflow -> 0
    man |= 0x800000u;
    const int32_t shift = 14 - exp;
    const uint32_t half_man = man >> shift;
    const uint32_t rem = man & ((1u << shift) - 1);
    uint32_t rounded = half_man;
    const uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (half_man & 1))) rounded += 1;
    return static_cast<uint16_t>(sign | rounded);
  }
  const uint32_t half_man = man >> 13;
  const uint32_t rem = man & 0x1FFFu;
  uint32_t rounded = half_man;
  if (rem > 0x1000u || (rem == 0x1000u && (half_man & 1))) rounded += 1;
  if (rounded & 0x400u) {  // mantissa overflow
    rounded = 0;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | rounded);
}

bool Qwen3GgufModel::validate_metadata(std::string* err) {
  std::string arch;
  if (!gguf_.get_str("general.architecture", &arch) || arch != "qwen3") {
    return set_error(err, "general.architecture must be 'qwen3', got '" + arch + "'");
  }
  struct IntCheck {
    const char* key;
    int32_t expected;
  };
  const IntCheck checks[] = {
      {"qwen3.block_count", config_.num_layers},
      {"qwen3.embedding_length", config_.hidden_size},
      {"qwen3.feed_forward_length", config_.intermediate_size},
      {"qwen3.attention.head_count", config_.num_q_heads},
      {"qwen3.attention.head_count_kv", config_.num_kv_heads},
  };
  for (const auto& c : checks) {
    int32_t got = 0;
    if (!gguf_.get_i32(c.key, &got)) {
      return set_error(err, std::string("missing metadata key ") + c.key);
    }
    if (got != c.expected) {
      return set_error(err, std::string(c.key) + " = " + std::to_string(got) + ", expected " +
                                std::to_string(c.expected) + " (frozen Qwen3-1.7B config; " +
                                "refusing to switch the runtime to another model size)");
    }
  }
  int32_t key_len = 0, value_len = 0, ctx = 0;
  if (!gguf_.get_i32("qwen3.attention.key_length", &key_len) || key_len != config_.head_dim) {
    return set_error(err, "qwen3.attention.key_length must be 128, got " + std::to_string(key_len));
  }
  if (!gguf_.get_i32("qwen3.attention.value_length", &value_len) || value_len != config_.head_dim) {
    return set_error(err, "qwen3.attention.value_length must be 128");
  }
  if (gguf_.get_i32("qwen3.context_length", &ctx)) config_.gguf_context = ctx;

  float rope_theta = 0.0f, rms_eps = 0.0f;
  if (!gguf_.get_f32("qwen3.rope.freq_base", &rope_theta) ||
      !nearly_equal(rope_theta, config_.rope_theta, 1e-3)) {
    return set_error(err, "qwen3.rope.freq_base must be ~1000000.0, got " +
                              std::to_string(rope_theta));
  }
  if (!gguf_.get_f32("qwen3.attention.layer_norm_rms_epsilon", &rms_eps) ||
      std::fabs(rms_eps - config_.rms_norm_eps) > 1e-9) {
    return set_error(err, "qwen3.attention.layer_norm_rms_epsilon must be ~1e-6");
  }
  config_.rope_theta = rope_theta;
  config_.rms_norm_eps = rms_eps;

  // Vocab comes from token_embd.weight's logical shape (there is no
  // qwen3.vocab_size metadata key in this file).
  const GgufTensorInfo* embd = gguf_.find("token_embd.weight");
  if (embd == nullptr) return set_error(err, "missing tensor token_embd.weight");
  if (embd->logical.size() != 2) {
    return set_error(err, "token_embd.weight must be 2-D, got " + shape_str(embd->logical));
  }
  if (embd->logical[1] != config_.hidden_size) {
    return set_error(err, "token_embd.weight logical shape " + shape_str(embd->logical) +
                              " does not match H=" + std::to_string(config_.hidden_size));
  }
  config_.vocab_size = static_cast<int32_t>(embd->logical[0]);
  if (config_.vocab_size != 151936) {
    return set_error(err, "vocab_size " + std::to_string(config_.vocab_size) + " != 151936");
  }
  if (!config_.validate(err)) return false;
  return true;
}

bool Qwen3GgufModel::load_tokenizer_metadata(std::string* err) {
  if (!gguf_.get_str("tokenizer.ggml.model", &tok_data_.model)) {
    return set_error(err, "missing tokenizer.ggml.model");
  }
  gguf_.get_str("tokenizer.ggml.pre", &tok_data_.pre);
  if (!gguf_.get_str_array("tokenizer.ggml.tokens", &tok_data_.tokens)) {
    return set_error(err, "missing tokenizer.ggml.tokens");
  }
  if (!gguf_.get_str_array("tokenizer.ggml.merges", &tok_data_.merges)) {
    return set_error(err, "missing tokenizer.ggml.merges");
  }
  if (!gguf_.get_i32_array("tokenizer.ggml.token_type", &tok_data_.token_type)) {
    return set_error(err, "missing tokenizer.ggml.token_type");
  }
  int32_t bos = -1, eos = -1, pad = -1;
  gguf_.get_i32("tokenizer.ggml.bos_token_id", &bos);
  gguf_.get_i32("tokenizer.ggml.eos_token_id", &eos);
  gguf_.get_i32("tokenizer.ggml.padding_token_id", &pad);
  bool add_bos = false;
  gguf_.get_bool("tokenizer.ggml.add_bos_token", &add_bos);
  tok_data_.bos = bos;
  tok_data_.eos = eos;
  tok_data_.pad = pad;
  tok_data_.add_bos = add_bos;

  if (tok_data_.model != "gpt2") {
    return set_error(err, "tokenizer.ggml.model must be 'gpt2', got '" + tok_data_.model + "'");
  }
  if (static_cast<int64_t>(tok_data_.tokens.size()) > config_.vocab_size) {
    return set_error(err, "tokenizer has more tokens than the embedding rows");
  }
  if (eos < 0 || eos >= config_.vocab_size) {
    return set_error(err, "tokenizer.ggml.eos_token_id out of range");
  }
  return true;
}

bool Qwen3GgufModel::read_matrix_host_f16(const GgufTensorInfo& t,
                                          std::vector<uint16_t>* host_f16, std::string* err) {
  if (t.type == GgmlType::kQ8_0) {
    return set_error(err, "tensor " + t.name +
                              " is Q8_0: unsupported dtype for weight_format=f16_gguf "
                              "(this task must NOT use Q8_0/INT8)");
  }
  const int64_t n = static_cast<int64_t>(t.numel());
  host_f16->resize(static_cast<size_t>(n));
  if (t.type == GgmlType::kF16) {
    if (!gguf_.read_tensor(t, host_f16->data(), err)) return false;
  } else if (t.type == GgmlType::kF32) {
    std::vector<float> src(static_cast<size_t>(n));
    if (!gguf_.read_tensor(t, src.data(), err)) return false;
    for (int64_t i = 0; i < n; ++i) {
      (*host_f16)[static_cast<size_t>(i)] = fp32_to_fp16(src[static_cast<size_t>(i)]);
    }
  } else {
    return set_error(err, "tensor " + t.name + " has unsupported ggml type " +
                              ggml_type_name(t.type));
  }
  return true;
}

bool Qwen3GgufModel::materialize_matrix(const GgufTensorInfo& t, DeviceTensor* out,
                                         std::string* err) {
  std::vector<uint16_t> host;
  if (!read_matrix_host_f16(t, &host, err)) return false;
  const size_t bytes = host.size() * sizeof(uint16_t);
  if (!out->buffer.allocate(bytes, "weight " + t.name, err)) return false;
  if (!out->buffer.upload(host.data(), bytes, err)) return false;
  out->shape = t.logical;
  out->dtype = ACL_FLOAT16;
  out->src_type = t.type;
  out->bytes = bytes;
  return true;
}

bool Qwen3GgufModel::materialize_norm(const GgufTensorInfo& t, DeviceTensor* out,
                                      std::string* err) {
  if (t.type == GgmlType::kQ8_0) {
    return set_error(err, "norm tensor " + t.name + " is Q8_0: unsupported");
  }
  const int64_t n = static_cast<int64_t>(t.numel());
  std::vector<float> host(static_cast<size_t>(n));
  if (t.type == GgmlType::kF32) {
    if (!gguf_.read_tensor(t, host.data(), err)) return false;
  } else if (t.type == GgmlType::kF16) {
    std::vector<uint16_t> src(static_cast<size_t>(n));
    if (!gguf_.read_tensor(t, src.data(), err)) return false;
    for (int64_t i = 0; i < n; ++i) {
      host[static_cast<size_t>(i)] = fp16_to_fp32(src[static_cast<size_t>(i)]);
    }
  } else {
    return set_error(err, "norm tensor " + t.name + " has unsupported ggml type");
  }
  const size_t bytes = static_cast<size_t>(n) * sizeof(float);
  if (!out->buffer.allocate(bytes, "norm " + t.name, err)) return false;
  if (!out->buffer.upload(host.data(), bytes, err)) return false;
  out->shape = t.logical;
  out->dtype = ACL_FLOAT;
  out->src_type = t.type;
  out->bytes = bytes;
  return true;
}

bool Qwen3GgufModel::materialize(std::string* err) {
  const int32_t H = config_.hidden_size;
  const int32_t I = config_.intermediate_size;
  const int32_t D = config_.head_dim;
  const int32_t Q = config_.q_size;
  const int32_t KV = config_.kv_size;
  const int32_t V = config_.vocab_size;

  auto expect_shape = [&](const GgufTensorInfo* t, std::vector<int64_t> want) -> bool {
    if (t == nullptr) {
      return set_error(err, "missing required tensor (expected shape " + shape_str(want) + ")");
    }
    if (t->logical != want) {
      return set_error(err, "tensor " + t->name + " has logical shape " + shape_str(t->logical) +
                                ", expected " + shape_str(want));
    }
    return true;
  };

  int64_t device_bytes = 0;
  int64_t derived_bytes = 0;  // iteration-10 P0.5 derived q gammas

  const GgufTensorInfo* embd = gguf_.find("token_embd.weight");
  if (!expect_shape(embd, {V, H})) return false;
  if (!materialize_matrix(*embd, &weights_.token_embd, err)) return false;
  device_bytes += weights_.token_embd.bytes;

  const GgufTensorInfo* out_norm = gguf_.find("output_norm.weight");
  if (!expect_shape(out_norm, {H})) return false;
  if (!materialize_norm(*out_norm, &weights_.output_norm, err)) return false;
  device_bytes += weights_.output_norm.bytes;

  // tie_word_embeddings=true: output.weight (when present) must be
  // byte-identical to token_embd.weight; lm_head then ALIASES the embedding
  // device buffer instead of allocating a second copy.  When absent, alias
  // silently (qwen3_1.7b_contract.md §2).
  const GgufTensorInfo* output = gguf_.find("output.weight");
  if (output != nullptr) {
    if (!expect_shape(output, {V, H})) return false;
    if (output->nbytes != embd->nbytes) {
      return set_error(err, "output.weight size differs from token_embd.weight despite tie");
    }
    const size_t chunk_bytes = 4ull << 20;
    std::vector<unsigned char> a(static_cast<size_t>(chunk_bytes));
    std::vector<unsigned char> b(static_cast<size_t>(chunk_bytes));
    for (uint64_t off = 0; off < output->nbytes; off += chunk_bytes) {
      const uint64_t n = std::min<uint64_t>(chunk_bytes, output->nbytes - off);
      if (!gguf_.read_bytes(*embd, off, a.data(), static_cast<size_t>(n), err)) return false;
      if (!gguf_.read_bytes(*output, off, b.data(), static_cast<size_t>(n), err)) return false;
      if (std::memcmp(a.data(), b.data(), static_cast<size_t>(n)) != 0) {
        return set_error(err,
                         "output.weight is NOT byte-identical to token_embd.weight at byte " +
                             std::to_string(off) + "; tie_word_embeddings=true requires identity "
                             "(refusing to alias different weights)");
      }
    }
    log_info("output.weight verified byte-identical to token_embd.weight; lm_head aliases it");
  } else {
    log_info("output.weight absent; tie_word_embeddings=true -> lm_head aliases token_embd.weight");
  }
  weights_.lm_head = &weights_.token_embd;
  weights_.lm_head_aliased = true;

  weights_.layers.resize(static_cast<size_t>(config_.num_layers));
  for (int32_t l = 0; l < config_.num_layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    Qwen3LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];
    const GgufTensorInfo* t = nullptr;

    // ---- non-fused matrices: o_proj, down_proj ------------------------------
    struct MatrixSpec {
      const char* suffix;
      std::vector<int64_t> shape;
      DeviceTensor* dst;
    };
    const MatrixSpec matrices[] = {
        {"attn_output.weight", {H, Q}, &lw.o_proj},
        {"ffn_down.weight", {H, I}, &lw.down_proj},
    };
    for (const auto& m : matrices) {
      t = gguf_.find(p + m.suffix);
      if (t == nullptr) return set_error(err, "missing tensor " + p + m.suffix);
      if (t->logical != m.shape) {
        return set_error(err, "tensor " + t->name + " has logical shape " + shape_str(t->logical) +
                                  ", expected " + shape_str(m.shape));
      }
      if (!materialize_matrix(*t, m.dst, err)) return false;
      device_bytes += m.dst->bytes;
    }

    // ---- fused QKV = concat(Q,K,V,dim=0) -> [Q+2*KV, H] (contract order) ----
    // One device buffer holds all three row blocks; q_proj/k_proj/v_proj become
    // non-owning alias_ptr views so device_weight_bytes is unchanged and there
    // is zero extra HBM.  A single aclnnMm at runtime replaces three.
    {
      const GgufTensorInfo* tq = gguf_.find(p + "attn_q.weight");
      const GgufTensorInfo* tk = gguf_.find(p + "attn_k.weight");
      const GgufTensorInfo* tv = gguf_.find(p + "attn_v.weight");
      if (tq == nullptr || tk == nullptr || tv == nullptr) {
        return set_error(err, "missing q/k/v tensor in " + p);
      }
      const std::vector<int64_t> qshape{Q, H}, kvshape{KV, H};
      if (tq->logical != qshape || tk->logical != kvshape || tv->logical != kvshape) {
        return set_error(err, "q/k/v shape mismatch in " + p);
      }
      std::vector<uint16_t> hq, hk, hv;
      if (!read_matrix_host_f16(*tq, &hq, err) || !read_matrix_host_f16(*tk, &hk, err) ||
          !read_matrix_host_f16(*tv, &hv, err)) {
        return false;
      }
      const int64_t qkv_rows = Q + 2 * KV;  // 4096
      std::vector<uint16_t> qkv_host;
      qkv_host.reserve(static_cast<size_t>(qkv_rows * H));
      qkv_host.insert(qkv_host.end(), hq.begin(), hq.end());
      qkv_host.insert(qkv_host.end(), hk.begin(), hk.end());
      qkv_host.insert(qkv_host.end(), hv.begin(), hv.end());
      const size_t qkv_bytes = qkv_host.size() * sizeof(uint16_t);
      if (!lw.qkv_proj.buffer.allocate(qkv_bytes, "qkv_proj " + p, err)) return false;
      if (!lw.qkv_proj.buffer.upload(qkv_host.data(), qkv_bytes, err)) return false;
      lw.qkv_proj.shape = {qkv_rows, H};
      lw.qkv_proj.dtype = ACL_FLOAT16;
      lw.qkv_proj.src_type = tq->type;
      lw.qkv_proj.bytes = qkv_bytes;
      uint16_t* base = static_cast<uint16_t*>(lw.qkv_proj.data());
      lw.q_proj.alias_ptr = base;
      lw.q_proj.shape = {Q, H};
      lw.q_proj.dtype = ACL_FLOAT16;
      lw.q_proj.src_type = tq->type;
      lw.q_proj.bytes = static_cast<size_t>(Q) * static_cast<size_t>(H) * sizeof(uint16_t);
      lw.k_proj.alias_ptr = base + static_cast<size_t>(Q) * static_cast<size_t>(H);
      lw.k_proj.shape = {KV, H};
      lw.k_proj.dtype = ACL_FLOAT16;
      lw.k_proj.src_type = tk->type;
      lw.k_proj.bytes = static_cast<size_t>(KV) * static_cast<size_t>(H) * sizeof(uint16_t);
      lw.v_proj.alias_ptr = base + static_cast<size_t>(Q + KV) * static_cast<size_t>(H);
      lw.v_proj.shape = {KV, H};
      lw.v_proj.dtype = ACL_FLOAT16;
      lw.v_proj.src_type = tv->type;
      lw.v_proj.bytes = static_cast<size_t>(KV) * static_cast<size_t>(H) * sizeof(uint16_t);
      device_bytes += static_cast<int64_t>(qkv_bytes);
    }

    // ---- fused gate_up = concat(gate,up,dim=0) -> [2I, H] (contract order) ---
    {
      const GgufTensorInfo* tg = gguf_.find(p + "ffn_gate.weight");
      const GgufTensorInfo* tu = gguf_.find(p + "ffn_up.weight");
      if (tg == nullptr || tu == nullptr) {
        return set_error(err, "missing gate/up tensor in " + p);
      }
      const std::vector<int64_t> ishape{I, H};
      if (tg->logical != ishape || tu->logical != ishape) {
        return set_error(err, "gate/up shape mismatch in " + p);
      }
      std::vector<uint16_t> hg, hu;
      if (!read_matrix_host_f16(*tg, &hg, err) || !read_matrix_host_f16(*tu, &hu, err)) {
        return false;
      }
      const int64_t gu_rows = 2 * I;  // 12288
      std::vector<uint16_t> gu_host;
      gu_host.reserve(static_cast<size_t>(gu_rows * H));
      gu_host.insert(gu_host.end(), hg.begin(), hg.end());
      gu_host.insert(gu_host.end(), hu.begin(), hu.end());
      const size_t gu_bytes = gu_host.size() * sizeof(uint16_t);
      if (!lw.gate_up_proj.buffer.allocate(gu_bytes, "gate_up_proj " + p, err)) return false;
      if (!lw.gate_up_proj.buffer.upload(gu_host.data(), gu_bytes, err)) return false;
      lw.gate_up_proj.shape = {gu_rows, H};
      lw.gate_up_proj.dtype = ACL_FLOAT16;
      lw.gate_up_proj.src_type = tg->type;
      lw.gate_up_proj.bytes = gu_bytes;
      uint16_t* base = static_cast<uint16_t*>(lw.gate_up_proj.data());
      lw.gate_proj.alias_ptr = base;
      lw.gate_proj.shape = {I, H};
      lw.gate_proj.dtype = ACL_FLOAT16;
      lw.gate_proj.src_type = tg->type;
      lw.gate_proj.bytes = static_cast<size_t>(I) * static_cast<size_t>(H) * sizeof(uint16_t);
      lw.up_proj.alias_ptr = base + static_cast<size_t>(I) * static_cast<size_t>(H);
      lw.up_proj.shape = {I, H};
      lw.up_proj.dtype = ACL_FLOAT16;
      lw.up_proj.src_type = tu->type;
      lw.up_proj.bytes = static_cast<size_t>(I) * static_cast<size_t>(H) * sizeof(uint16_t);
      device_bytes += static_cast<int64_t>(gu_bytes);
    }

    const struct NormSpec {
      const char* suffix;
      std::vector<int64_t> shape;
      DeviceTensor* dst;
    } norms[] = {
        {"attn_norm.weight", {H}, &lw.attn_norm}, {"ffn_norm.weight", {H}, &lw.ffn_norm},
        {"attn_q_norm.weight", {D}, &lw.q_norm},  {"attn_k_norm.weight", {D}, &lw.k_norm},
    };
    for (const auto& ns : norms) {
      t = gguf_.find(p + ns.suffix);
      if (t == nullptr) return set_error(err, "missing tensor " + p + ns.suffix);
      if (t->logical != ns.shape) {
        return set_error(err, "tensor " + t->name + " has logical shape " + shape_str(t->logical) +
                                  ", expected " + shape_str(ns.shape));
      }
      if (!materialize_norm(*t, ns.dst, err)) return false;
      device_bytes += ns.dst->bytes;
    }

    // ---- iteration-10 P0.5: DERIVED scaled q gamma -------------------------
    // q_norm_scaled = q_norm / sqrt(head_dim), built by reading the uploaded
    // fp32 q_norm back, scaling on host and uploading a fresh [D] buffer.  The
    // loaded q_norm bytes are never mutated (G3 fingerprints them) and the
    // result is accounted separately as derived_weight_bytes.
    {
      const size_t n = static_cast<size_t>(D);
      std::vector<float> gamma(n, 0.0f);
      if (aclrtMemcpy(gamma.data(), n * sizeof(float), lw.q_norm.data(), n * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        return set_error(err, "D2H read of q_norm for the derived scaled gamma failed");
      }
      const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
      for (size_t i = 0; i < n; ++i) gamma[i] = gamma[i] * inv_sqrt_d;
      lw.q_norm_scaled.shape = {D};
      lw.q_norm_scaled.dtype = ACL_FLOAT;
      lw.q_norm_scaled.src_type = GgmlType::kF32;
      lw.q_norm_scaled.bytes = n * sizeof(float);
      if (!lw.q_norm_scaled.buffer.allocate(lw.q_norm_scaled.bytes, "q_norm_scaled " + p, err)) {
        return false;
      }
      if (!lw.q_norm_scaled.buffer.upload(gamma.data(), lw.q_norm_scaled.bytes, err)) return false;
      derived_bytes += static_cast<int64_t>(lw.q_norm_scaled.bytes);
    }
  }

  report_.device_weight_bytes = device_bytes;
  report_.derived_weight_bytes = derived_bytes;
  return true;
}

bool Qwen3GgufModel::verify_known_tensors(std::string* err) {
  if (fingerprint_ok_) return true;

  // 1) Value fingerprints, read back FROM DEVICE (D2H) after upload.
  struct DeviceRead {
    const char* name;
    const void* ptr;
    bool is_f16;
  };
  const DeviceRead reads[] = {
      {"token_embd.weight", weights_.token_embd.data(), true},
      {"blk.0.attn_q_norm.weight", weights_.layers[0].q_norm.data(), false},
      {"blk.0.attn_k_norm.weight", weights_.layers[0].k_norm.data(), false},
      {"blk.0.attn_norm.weight", weights_.layers[0].attn_norm.data(), false},
      {"blk.0.ffn_norm.weight", weights_.layers[0].ffn_norm.data(), false},
      {"output_norm.weight", weights_.output_norm.data(), false},
      // q_proj is now an alias view into the fused qkv_proj buffer (offset 0);
      // data() honours the alias, ptr() would be null.
      {"blk.0.attn_q.weight", weights_.layers[0].q_proj.data(), true},
      {"blk.27.ffn_down.weight", weights_.layers[27].down_proj.data(), true},
  };

  for (const Fingerprint& fp : kFingerprints) {
    const DeviceRead* found = nullptr;
    for (const DeviceRead& r : reads) {
      if (std::strcmp(r.name, fp.tensor) == 0) {
        found = &r;
        break;
      }
    }
    if (found == nullptr) return set_error(err, std::string("no device read for ") + fp.tensor);

    float got[4] = {0, 0, 0, 0};
    if (found->is_f16) {
      uint16_t raw[4];
      if (aclrtMemcpy(raw, sizeof(raw), found->ptr, sizeof(raw), ACL_MEMCPY_DEVICE_TO_HOST) !=
          ACL_SUCCESS) {
        return set_error(err, std::string("D2H fingerprint read failed for ") + fp.tensor);
      }
      for (int i = 0; i < 4; ++i) got[i] = fp16_to_fp32(raw[i]);
    } else {
      if (aclrtMemcpy(got, sizeof(got), found->ptr, sizeof(got), ACL_MEMCPY_DEVICE_TO_HOST) !=
          ACL_SUCCESS) {
        return set_error(err, std::string("D2H fingerprint read failed for ") + fp.tensor);
      }
    }
    for (int i = 0; i < 4; ++i) {
      if (!nearly_equal(got[i], fp.first4[static_cast<size_t>(i)], 1e-6)) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "GATE G1 fingerprint mismatch for %s[%d]: device read %.10g, expected "
                      "%.10g (data_offset=%llu; wrong base %llu would give garbage — loader "
                      "offsets are wrong)",
                      fp.tensor, i, static_cast<double>(got[i]),
                      static_cast<double>(fp.first4[static_cast<size_t>(i)]),
                      static_cast<unsigned long long>(gguf_.data_offset()),
                      static_cast<unsigned long long>(kWrongDataBase));
        return set_error(err, buf);
      }
    }
  }

  // 2) Mandatory negative control: the same tensor read at the WRONG base
  //    align_up(kv_end,32) = 5933280 decodes to all-finite garbage
  //    [1375.0, 822.5, ...].  Prove our values are NOT those, i.e. the
  //    fingerprint actually discriminates the two bases.
  {
    const GgufTensorInfo* embd = gguf_.find("token_embd.weight");
    if (embd == nullptr) return set_error(err, "missing token_embd.weight for negative control");
    const int fd = ::open(gguf_path_.c_str(), O_RDONLY);
    if (fd < 0) return set_error(err, "cannot reopen GGUF for the negative control");
    uint16_t wrong_raw[6];
    const off_t wrong_off = static_cast<off_t>(kWrongDataBase + embd->offset);
    const ssize_t nread = ::pread(fd, wrong_raw, sizeof(wrong_raw), wrong_off);
    ::close(fd);
    if (nread != static_cast<ssize_t>(sizeof(wrong_raw))) {
      return set_error(err, "negative-control read at wrong base failed");
    }
    float wrong[6];
    bool all_finite = true;
    for (int i = 0; i < 6; ++i) {
      wrong[i] = fp16_to_fp32(wrong_raw[static_cast<size_t>(i)]);
      if (!std::isfinite(wrong[i])) all_finite = false;
    }
    if (!all_finite) {
      return set_error(err, "negative control: wrong-base values are not the expected finite garbage");
    }
    for (int i = 0; i < 6; ++i) {
      if (!nearly_equal(wrong[i], kWrongBaseFirst6[i], 1e-3)) {
        return set_error(err, "negative control: wrong-base read does not reproduce the known "
                              "garbage fingerprint; file layout assumption broken");
      }
    }
    uint16_t device_raw[6];
    if (aclrtMemcpy(device_raw, sizeof(device_raw), weights_.token_embd.ptr(),
                    sizeof(device_raw), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
      return set_error(err, "D2H read for negative control failed");
    }
    bool any_differs = false;
    for (int i = 0; i < 6; ++i) {
      if (!nearly_equal(fp16_to_fp32(device_raw[i]), wrong[i], 1e-6)) any_differs = true;
    }
    if (!any_differs) {
      return set_error(err,
                       "GATE G1 FAILED: device embedding equals the wrong-base 5933280 garbage; "
                       "data_offset must be align_up(tensor_info_end, alignment) = " +
                           std::to_string(gguf_.data_offset()));
    }
  }

  // 3) Iteration-9 W2: the fused projection buffers.  q_proj/k_proj/v_proj and
  //    gate_proj/up_proj are non-owning alias views that MUST resolve to the
  //    exact contract row-block offsets inside qkv_proj / gate_up_proj
  //    (Q|K|V and gate|up).  A wrong base here would silently feed the wrong
  //    weight rows to the fused matmul.
  {
    const Qwen3LayerWeights& l0 = weights_.layers[0];
    const int64_t H = config_.hidden_size;
    const int64_t Q = config_.q_size;
    const int64_t KV = config_.kv_size;
    const int64_t I = config_.intermediate_size;
    const uint16_t* qkv = static_cast<const uint16_t*>(l0.qkv_proj.data());
    if (qkv == nullptr || l0.q_proj.data() != qkv ||
        l0.k_proj.data() != qkv + static_cast<size_t>(Q) * static_cast<size_t>(H) ||
        l0.v_proj.data() != qkv + static_cast<size_t>(Q + KV) * static_cast<size_t>(H)) {
      return set_error(err,
                       "GATE G1 FAILED: q/k/v aliases do not resolve to the fused qkv_proj "
                       "row blocks in Q|K|V order");
    }
    if (l0.qkv_proj.shape != std::vector<int64_t>{Q + 2 * KV, H}) {
      return set_error(err, "GATE G1 FAILED: qkv_proj shape != [Q+2*KV, H]");
    }
    const uint16_t* gu = static_cast<const uint16_t*>(l0.gate_up_proj.data());
    if (gu == nullptr || l0.gate_proj.data() != gu ||
        l0.up_proj.data() != gu + static_cast<size_t>(I) * static_cast<size_t>(H)) {
      return set_error(err,
                       "GATE G1 FAILED: gate/up aliases do not resolve to the fused gate_up_proj "
                       "row blocks in gate|up order");
    }
    if (l0.gate_up_proj.shape != std::vector<int64_t>{2 * I, H}) {
      return set_error(err, "GATE G1 FAILED: gate_up_proj shape != [2I, H]");
    }
  }

  // 4) Offset invariants from test_spec G3.
  if (gguf_.data_offset() != 5951584 || gguf_.tensor_info_end() != 5951573 ||
      gguf_.kv_end() != 5933267 || gguf_.sum_tensor_bytes() != 4063727616ull ||
      gguf_.file_size() != 4069679200ull || gguf_.n_tensors() != 311 || gguf_.n_kv() != 34) {
    return set_error(err, "GGUF offset invariants do not match the frozen model file (" +
                              std::string("data_offset=") + std::to_string(gguf_.data_offset()) +
                              ", tensor_info_end=" + std::to_string(gguf_.tensor_info_end()) +
                              ", kv_end=" + std::to_string(gguf_.kv_end()) +
                              ", sum_nbytes=" + std::to_string(gguf_.sum_tensor_bytes()) +
                              ", file_size=" + std::to_string(gguf_.file_size()) +
                              ", n_tensors=" + std::to_string(gguf_.n_tensors()) +
                              ", n_kv=" + std::to_string(gguf_.n_kv()) + ")");
  }

  fingerprint_ok_ = true;
  log_info("gate G1 passed: device fingerprints match base 5951584; wrong base 5933280 rejected");
  return true;
}

bool Qwen3GgufModel::load(const std::string& path, std::string* err) {
  gguf_path_ = path;
  if (!gguf_.open(path, err)) return false;

  report_.file_size = gguf_.file_size();
  report_.tensor_info_end = gguf_.tensor_info_end();
  report_.kv_end = gguf_.kv_end();
  report_.data_offset = gguf_.data_offset();
  report_.alignment = gguf_.alignment();
  report_.sum_tensor_bytes = gguf_.sum_tensor_bytes();
  report_.n_tensors = gguf_.n_tensors();
  report_.n_kv = gguf_.n_kv();

  if (!validate_metadata(err)) return false;
  if (!load_tokenizer_metadata(err)) return false;
  if (!materialize(err)) return false;
  if (!verify_known_tensors(err)) return false;

  log_info("model loaded: " + config_.describe() + "; device weights " +
           std::to_string(report_.device_weight_bytes) + " bytes; data_offset=" +
           std::to_string(report_.data_offset));
  return true;
}

std::string Qwen3GgufModel::load_report_json() const {
  JsonValue root = JsonValue::make_object();
  root.set("architecture", JsonValue(std::string("qwen3")));
  root.set("n_layer", JsonValue(config_.num_layers));
  root.set("dim", JsonValue(config_.hidden_size));
  root.set("hidden_dim", JsonValue(config_.intermediate_size));
  root.set("n_head", JsonValue(config_.num_q_heads));
  root.set("n_kv_head", JsonValue(config_.num_kv_heads));
  root.set("head_dim", JsonValue(config_.head_dim));
  root.set("vocab_size", JsonValue(config_.vocab_size));
  root.set("rope_theta", JsonValue(static_cast<double>(config_.rope_theta)));
  root.set("rms_eps", JsonValue(static_cast<double>(config_.rms_norm_eps)));
  root.set("seq_len", JsonValue(config_.max_seq_len));
  root.set("kv_bytes", JsonValue(config_.kv_pool_bytes()));
  root.set("file_size", JsonValue(static_cast<int64_t>(report_.file_size)));
  root.set("tensor_info_end", JsonValue(static_cast<int64_t>(report_.tensor_info_end)));
  root.set("kv_end", JsonValue(static_cast<int64_t>(report_.kv_end)));
  root.set("alignment", JsonValue(static_cast<int64_t>(report_.alignment)));
  root.set("data_offset", JsonValue(static_cast<int64_t>(report_.data_offset)));
  root.set("sum_tensor_bytes", JsonValue(static_cast<int64_t>(report_.sum_tensor_bytes)));
  root.set("n_tensors", JsonValue(static_cast<int64_t>(report_.n_tensors)));
  root.set("n_kv", JsonValue(static_cast<int64_t>(report_.n_kv)));
  root.set("device_weight_bytes", JsonValue(report_.device_weight_bytes));
  root.set("derived_weight_bytes", JsonValue(report_.derived_weight_bytes));
  root.set("tie_word_embeddings", JsonValue(config_.tie_word_embeddings));
  root.set("weight_format", JsonValue(std::string("f16_gguf")));
  return root.dump();
}

std::string Qwen3GgufModel::fingerprint_report() const {
  JsonValue root = JsonValue::make_object();
  root.set("data_offset", JsonValue(static_cast<int64_t>(report_.data_offset)));
  root.set("gate_g1_passed", JsonValue(fingerprint_ok_));
  JsonValue entries = JsonValue::make_array();
  for (const Fingerprint& fp : kFingerprints) {
    JsonValue e = JsonValue::make_object();
    e.set("tensor", JsonValue(std::string(fp.tensor)));
    e.set("dtype", JsonValue(std::string(fp.is_f16 ? "F16" : "F32")));
    JsonValue vals = JsonValue::make_array();
    for (float v : fp.first4) vals.mutable_array().push_back(JsonValue(static_cast<double>(v)));
    e.set("first4", vals);
    entries.mutable_array().push_back(e);
  }
  root.set("fingerprints", entries);
  return root.dump();
}

}  // namespace metainfer
