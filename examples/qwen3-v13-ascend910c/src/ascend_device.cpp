#include "metainfer/ascend_device.hpp"

#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>

namespace metainfer {

namespace {
// Iteration-9 W1: the fused decode-attention route's workspace high-water mark
// is reached by the startup probes; a 256 MiB floor keeps every plausible
// aclnn workspace request inside the init-time allocation so serving never
// grows a workspace (device_allocation_count must stay flat in steady state).
constexpr size_t kInitialWorkspaceBytes = 256ull * 1024ull * 1024ull;
constexpr size_t kMaxWorkspaceBytes = 4ull * 1024ull * 1024ull * 1024ull;

// Iteration-13 W8 (review Issue #5): stable, allocation-free hash of a thread id
// (std::hash<std::thread::id> is unspecified).  Used only to answer "is the
// calling thread the one that bound the ACL context?" from pure host code, so an
// HTTP worker can be guarded without ever issuing an ACL query it has no context
// for.
uint64_t thread_hash() {
  std::ostringstream os;
  os << std::this_thread::get_id();
  const std::string s = os.str();
  uint64_t h = 1469598103934665603ull;
  for (const char c : s) {
    h ^= static_cast<uint64_t>(static_cast<unsigned char>(c));
    h *= 1099511628211ull;
  }
  return h;
}
}  // namespace

const char* op_family_name(OpFamily family) {
  switch (family) {
    case OpFamily::kMm: return "mm";
    case OpFamily::kBatchMatMul: return "batch_matmul";
    case OpFamily::kRmsNorm: return "rms_norm";
    case OpFamily::kAddRmsNorm: return "add_rms_norm";
    case OpFamily::kCast: return "cast";
    case OpFamily::kIndexSelect: return "index_select";
    case OpFamily::kIndexCopy: return "index_copy";
    case OpFamily::kMuls: return "muls";
    case OpFamily::kSilu: return "silu";
    case OpFamily::kMul: return "mul";
    case OpFamily::kSoftmax: return "softmax";
    case OpFamily::kAdd: return "add";
    case OpFamily::kMaxDim: return "max_dim";
    case OpFamily::kArgMax: return "argmax";
    case OpFamily::kAmax: return "amax";
    case OpFamily::kSwiGlu: return "swi_glu";
    case OpFamily::kRopeSinCos: return "rope_sin_cos";
    case OpFamily::kMemcpy: return "memcpy";
    case OpFamily::kOther: return "other";
    default: return "other";
  }
}

const char* acl_error_string(aclError code) {
  const char* msg = aclGetRecentErrMsg();
  if (msg != nullptr && msg[0] != '\0') return msg;
  return "no acl error message available";
}

AscendDevice& AscendDevice::instance() {
  static AscendDevice device;
  return device;
}

AscendDevice::~AscendDevice() { shutdown(); }

bool AscendDevice::initialize(int32_t device_id, std::string* err) {
  if (ready_) return true;

  aclError rc = aclInit(nullptr);
  if (rc != ACL_SUCCESS && rc != ACL_ERROR_REPEAT_INITIALIZE) {
    return set_error(err, "aclInit failed (code=" + std::to_string(rc) + "): " +
                              acl_error_string(rc));
  }
  rc = aclrtSetDevice(device_id);
  if (rc != ACL_SUCCESS) {
    return set_error(err, "aclrtSetDevice(" + std::to_string(device_id) +
                              ") failed (code=" + std::to_string(rc) + "): " +
                              acl_error_string(rc));
  }
  // Capture the default context that aclrtSetDevice implicitly created and
  // bound to THIS thread.  Other threads (HTTP workers) must re-bind it via
  // bind_to_current_thread() before issuing any ACL work.
  aclrtContext ctx = nullptr;
  rc = aclrtGetCurrentContext(&ctx);
  if (rc != ACL_SUCCESS || ctx == nullptr) {
    aclrtResetDevice(device_id);
    return set_error(err, "aclrtGetCurrentContext failed (code=" + std::to_string(rc) +
                              "): " + acl_error_string(rc));
  }
  context_ = ctx;
  // The thread that ran aclrtSetDevice implicitly owns the default context.
  bound_thread_hash_.store(thread_hash(), std::memory_order_relaxed);
  rc = aclrtCreateStream(&stream_);
  if (rc != ACL_SUCCESS) {
    aclrtResetDevice(device_id);
    return set_error(err, "aclrtCreateStream failed (code=" + std::to_string(rc) + "): " +
                              acl_error_string(rc));
  }
  device_id_ = device_id;
  const char* soc = aclrtGetSocName();
  soc_name_ = (soc != nullptr) ? std::string(soc) : std::string("unknown");
  ready_ = true;
  log_info("ACL initialised on device " + std::to_string(device_id) + ", soc=" + soc_name_);
  return true;
}

void AscendDevice::shutdown() {
  if (!ready_) return;
  if (stream_ != nullptr) {
    aclrtSynchronizeStream(stream_);
    aclrtDestroyStream(stream_);
    stream_ = nullptr;
  }
  // The default context is released by aclrtResetDevice; never destroy it
  // explicitly (aclrtDestroyContext only accepts aclrtCreateContext contexts).
  context_ = nullptr;
  aclrtResetDevice(device_id_);
  ready_ = false;
  device_id_ = -1;
}

bool AscendDevice::current_thread_bound() const noexcept {
  const uint64_t mine = thread_hash();
  return mine != 0 && bound_thread_hash_.load(std::memory_order_relaxed) == mine;
}

bool AscendDevice::bind_to_current_thread(std::string* err) const {
  if (!ready_) return set_error(err, "ACL device is not initialised");
  if (context_ == nullptr) return set_error(err, "ACL context was never captured");
  const aclError rc = aclrtSetCurrentContext(context_);
  if (rc != ACL_SUCCESS) {
    return set_error(err, "aclrtSetCurrentContext failed (code=" + std::to_string(rc) +
                              "): " + acl_error_string(rc));
  }
  const_cast<AscendDevice*>(this)->bound_thread_hash_.store(thread_hash(),
                                                            std::memory_order_relaxed);
  return true;
}

bool AscendDevice::synchronize(std::string* err) const {
  if (!ready_) return set_error(err, "ACL device is not initialised");
  const aclError rc = aclrtSynchronizeStream(stream_);
  if (rc != ACL_SUCCESS) {
    return set_error(err, std::string("aclrtSynchronizeStream failed (code=") +
                              std::to_string(rc) + "): " + acl_error_string(rc));
  }
  return true;
}

bool AscendDevice::mem_info(size_t* free_bytes, size_t* total_bytes, std::string* err) const {
  if (!ready_) return set_error(err, "ACL device is not initialised");
  size_t free_hbm = 0, total_hbm = 0;
  aclError rc = aclrtGetMemInfo(ACL_HBM_MEM, &free_hbm, &total_hbm);
  if (rc != ACL_SUCCESS) {
    return set_error(err, std::string("aclrtGetMemInfo failed (code=") + std::to_string(rc) +
                              "): " + acl_error_string(rc));
  }
  if (free_bytes != nullptr) *free_bytes = free_hbm;
  if (total_bytes != nullptr) *total_bytes = total_hbm;
  return true;
}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
  if (this != &other) {
    free();
    ptr_ = other.ptr_;
    bytes_ = other.bytes_;
    other.ptr_ = nullptr;
    other.bytes_ = 0;
  }
  return *this;
}

bool DeviceBuffer::allocate(size_t bytes, const std::string& what, std::string* err) {
  free();
  if (bytes == 0) return set_error(err, "refusing to allocate a zero-byte buffer for " + what);
  void* p = nullptr;
  const aclError rc = aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
  if (rc != ACL_SUCCESS || p == nullptr) {
    return set_error(err, "aclrtMalloc failed for " + what + " (" + std::to_string(bytes) +
                              " bytes, code=" + std::to_string(rc) + "): " + acl_error_string(rc));
  }
  ptr_ = p;
  bytes_ = bytes;
  bump_device_allocation_count();
  return true;
}

void DeviceBuffer::free() {
  if (ptr_ != nullptr) {
    aclrtFree(ptr_);
    ptr_ = nullptr;
    bytes_ = 0;
  }
}

bool DeviceBuffer::upload(const void* host, size_t bytes, std::string* err) const {
  if (ptr_ == nullptr) return set_error(err, "upload into a freed device buffer");
  if (bytes > bytes_) return set_error(err, "upload larger than the device buffer");
  const aclError rc = aclrtMemcpy(ptr_, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
  if (rc != ACL_SUCCESS) {
    return set_error(err, std::string("H2D memcpy failed (code=") + std::to_string(rc) +
                              "): " + acl_error_string(rc));
  }
  return true;
}

bool DeviceBuffer::upload_async(const void* host, size_t bytes, std::string* err) const {
  if (ptr_ == nullptr) return set_error(err, "upload into a freed device buffer");
  if (bytes > bytes_) return set_error(err, "upload larger than the device buffer");
  const aclError rc = aclrtMemcpyAsync(ptr_, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE,
                                       AscendDevice::instance().stream());
  if (rc != ACL_SUCCESS) {
    return set_error(err, std::string("async H2D memcpy failed (code=") + std::to_string(rc) +
                              "): " + acl_error_string(rc));
  }
  return true;
}

bool DeviceBuffer::download(void* host, size_t bytes, std::string* err) const {
  if (ptr_ == nullptr) return set_error(err, "download from a freed device buffer");
  if (bytes > bytes_) return set_error(err, "download larger than the device buffer");
  const aclError rc = aclrtMemcpy(host, bytes, ptr_, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
  if (rc != ACL_SUCCESS) {
    return set_error(err, std::string("D2H memcpy failed (code=") + std::to_string(rc) +
                              "): " + acl_error_string(rc));
  }
  return true;
}

bool DeviceBuffer::zero(std::string* err) const {
  if (ptr_ == nullptr) return set_error(err, "zeroing a freed device buffer");
  const aclError rc = aclrtMemset(ptr_, bytes_, 0, bytes_);
  if (rc != ACL_SUCCESS) {
    return set_error(err, std::string("aclrtMemset failed (code=") + std::to_string(rc) + "): " +
                              acl_error_string(rc));
  }
  return true;
}

AclnnHandles::~AclnnHandles() {
  for (const aclTensor* t : tensors_) {
    if (t != nullptr) aclDestroyTensor(t);
  }
  for (const aclScalar* s : scalars_) {
    if (s != nullptr) aclDestroyScalar(s);
  }
  for (void* p : scalar_storage_) {
    delete[] static_cast<double*>(p);
  }
}

aclTensor* AclnnHandles::tensor(const TensorView& view) {
  return tensor(view, view.dims, view.strides);
}

aclTensor* AclnnHandles::tensor(const TensorView& view, const std::vector<int64_t>& dims_override,
                                const std::vector<int64_t>& strides_override) {
  std::vector<int64_t> storage = view.storage;
  if (storage.empty()) storage = dims_override;
  const int64_t* stride_ptr = strides_override.empty() ? nullptr : strides_override.data();
  aclTensor* t = aclCreateTensor(dims_override.data(), dims_override.size(), view.dtype,
                                 stride_ptr, 0, ACL_FORMAT_ND, storage.data(), storage.size(),
                                 view.ptr);
  tensors_.push_back(t);
  // Iteration-11 C4: record the POD descriptor this operand contributes to the
  // prepared-executor key.  Anything the fixed-size descriptor cannot represent
  // (more than 4 dims, more than 6 operands) marks the site un-cacheable, so an
  // unrepresentable call can never collide with a representable one.
  if (dims_override.size() > OpKey::kMaxDims || strides_override.size() > OpKey::kMaxDims ||
      storage.size() > OpKey::kMaxDims || key_ops_.size() >= OpKey::kMaxOps) {
    key_overflow_ = true;
  } else {
    OpKeyOperand o;
    o.ptr = view.ptr;
    o.dtype = static_cast<int32_t>(view.dtype);
    o.ndim = static_cast<uint8_t>(dims_override.size());
    o.nstride = static_cast<uint8_t>(strides_override.size());
    o.nstorage = static_cast<uint8_t>(storage.size());
    for (size_t i = 0; i < dims_override.size(); ++i) o.dims[i] = dims_override[i];
    for (size_t i = 0; i < strides_override.size(); ++i) o.strides[i] = strides_override[i];
    for (size_t i = 0; i < storage.size(); ++i) o.storage[i] = storage[i];
    key_ops_.push_back(o);
  }
  return t;
}

aclScalar* AclnnHandles::scalar_f32(float value) {
  double* heap = new double[1];
  float* slot = reinterpret_cast<float*>(heap);
  *slot = value;
  aclScalar* s = aclCreateScalar(slot, ACL_FLOAT);
  scalar_storage_.push_back(heap);
  scalars_.push_back(s);
  key_attr_ = op_attr_mix(key_attr_, value);  // C4: scalar attrs are part of the key
  return s;
}

aclScalar* AclnnHandles::scalar_f64(double value) {
  double* heap = new double[1];
  heap[0] = value;
  aclScalar* s = aclCreateScalar(heap, ACL_DOUBLE);
  scalar_storage_.push_back(heap);
  scalars_.push_back(s);
  key_attr_ = op_attr_mix(key_attr_, value);  // C4: scalar attrs are part of the key
  return s;
}

// ---------------------------------------------------------------------------
// Iteration-11 C4: the prepared-executor cache implementation.
// ---------------------------------------------------------------------------
namespace {
constexpr size_t kOpCacheSlabBytes = 256ull * 1024ull * 1024ull;
constexpr size_t kOpCacheDefaultCapMb = 4096ull;
constexpr size_t kOpCacheAlignment = 32;  // platform profile: memory.alignment_bytes

uint64_t mix64(uint64_t h, uint64_t v) {
  h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  return h;
}
}  // namespace

const char* op_site_name(OpSiteId site) {
  switch (site) {
    case OpSiteId::kCastF32F16: return "cast_f32_f16";
    case OpSiteId::kCastF16F32: return "cast_f16_f32";
    case OpSiteId::kCastF32F16Strided: return "cast_f32_f16_strided";
    case OpSiteId::kCastContiguous: return "cast_contiguous";
    case OpSiteId::kIndexSelectEmbedding: return "index_select_embedding";
    case OpSiteId::kIndexSelectGather: return "index_select_gather";
    case OpSiteId::kIndexSelectRows: return "index_select_rows";
    case OpSiteId::kMmF16: return "mm_f16";
    case OpSiteId::kRmsNorm: return "rms_norm";
    case OpSiteId::kAddRmsNorm: return "add_rms_norm";
    case OpSiteId::kRopeSinCos: return "rope_sin_cos";
    case OpSiteId::kBatchMatMul: return "batch_matmul";
    case OpSiteId::kMuls: return "muls";
    case OpSiteId::kAdd: return "add";
    case OpSiteId::kAddMask: return "add_mask";
    case OpSiteId::kAddMaskExpanded: return "add_mask_expanded";
    case OpSiteId::kAddMaskBroadcast: return "add_mask_broadcast";
    case OpSiteId::kSoftmax: return "softmax";
    case OpSiteId::kSoftmaxF16Out: return "softmax_f16_out";
    case OpSiteId::kSilu: return "silu";
    case OpSiteId::kSiluStrided: return "silu_strided";
    case OpSiteId::kMul: return "mul";
    case OpSiteId::kMulStrided: return "mul_strided";
    case OpSiteId::kSwiGlu: return "swi_glu";
    case OpSiteId::kArgMax1D: return "argmax_1d";
    case OpSiteId::kArgMaxRows: return "argmax_rows";
    case OpSiteId::kMaxDimRows: return "max_dim_rows";
    case OpSiteId::kAmaxRows: return "amax_rows";
    case OpSiteId::kInplaceIndexCopy: return "inplace_index_copy";
    case OpSiteId::kIndexPutImpl: return "index_put_impl";
    case OpSiteId::kAddRmsNormF16Y: return "add_rms_norm_f16_y2";
    case OpSiteId::kSwiGluF16Out: return "swi_glu_f16_out";
    case OpSiteId::kRopeSinCosF16Out: return "rope_sin_cos_f16_out";
    case OpSiteId::kInplaceIndexCopyMerged: return "inplace_index_copy_merged";
    case OpSiteId::kIndexSelectGatherMerged: return "index_select_gather_merged";
    case OpSiteId::kAddMaskPrefillExpanded: return "add_mask_prefill_expanded";
    default: return "unknown";
  }
}

uint32_t op_attr_fnv1a(uint32_t seed, const void* data, size_t bytes) {
  const unsigned char* p = static_cast<const unsigned char*>(data);
  uint32_t h = seed;
  for (size_t i = 0; i < bytes; ++i) {
    h ^= static_cast<uint32_t>(p[i]);
    h *= 16777619u;
  }
  return h;
}

uint64_t OpKey::hash() const {
  uint64_t h = mix64(0x51ed2701ull, static_cast<uint64_t>(site));
  h = mix64(h, static_cast<uint64_t>(attr_hash));
  for (uint16_t i = 0; i < n_ops && i < kMaxOps; ++i) {
    const OpKeyOperand& o = ops[i];
    h = mix64(h, reinterpret_cast<uint64_t>(o.ptr));
    h = mix64(h, (static_cast<uint64_t>(o.dtype) << 32) | (static_cast<uint64_t>(o.ndim) << 16) |
                     o.nstride);
    for (uint8_t d = 0; d < o.ndim && d < kMaxDims; ++d) h = mix64(h, static_cast<uint64_t>(o.dims[d]));
    for (uint8_t d = 0; d < o.nstride && d < kMaxDims; ++d) {
      h = mix64(h, static_cast<uint64_t>(o.strides[d]));
    }
    for (uint8_t d = 0; d < o.nstorage && d < kMaxDims; ++d) {
      h = mix64(h, static_cast<uint64_t>(o.storage[d]));
    }
  }
  return h;
}

bool OpKey::operator==(const OpKey& other) const {
  if (site != other.site || n_ops != other.n_ops || attr_hash != other.attr_hash) return false;
  for (uint16_t i = 0; i < n_ops && i < kMaxOps; ++i) {
    const OpKeyOperand& a = ops[i];
    const OpKeyOperand& b = other.ops[i];
    if (a.ptr != b.ptr || a.dtype != b.dtype || a.ndim != b.ndim || a.nstride != b.nstride ||
        a.nstorage != b.nstorage) {
      return false;
    }
    for (uint8_t d = 0; d < kMaxDims; ++d) {
      if (a.dims[d] != b.dims[d] || a.strides[d] != b.strides[d] || a.storage[d] != b.storage[d]) {
        return false;
      }
    }
  }
  return true;
}

PreparedOpCache& op_cache() {
  static PreparedOpCache cache;
  // Resolved exactly once, at first use, so the route can never change under a
  // running tick.  Iteration 12: the cache is OPT-IN.  The default (no env, or
  // any value other than `on`) keeps the incumbent eager two-phase path
  // byte-for-byte, because iteration 11 measured the cached route as
  // numerically wrong (stale executors replayed against operands whose
  // shape/identity changed).
  static const bool resolved = [] {
    const char* env = std::getenv("METAINFER_OP_CACHE");
    const std::string v = (env != nullptr) ? std::string(env) : std::string();
    if (v == "on") {
      cache.set_enabled(true, "");
    } else if (!v.empty()) {
      cache.set_enabled(false, "METAINFER_OP_CACHE=" + v + ": the incumbent two-phase path "
                               "(prepare + launch per call) is used for every aclnn op");
    }
    return true;
  }();
  (void)resolved;
  return cache;
}

PreparedOpCache::~PreparedOpCache() { clear(); }

void PreparedOpCache::set_enabled(bool on, const std::string& reason) {
  enabled_ = on;
  disabled_reason_ = reason;
  if (!on) {
    log_info("aclnn prepared-executor cache disabled: " +
             (reason.empty() ? std::string("METAINFER_OP_CACHE=eager") : reason));
  }
}

size_t PreparedOpCache::probe_slot(const OpKey& key) const {
  const uint64_t h = key.hash();
  size_t idx = static_cast<size_t>(h & static_cast<uint64_t>(kSlots - 1));
  for (size_t step = 0; step < kSlots; ++step) {
    const Slot& s = slots_[idx];
    if (!s.used || s.key == key) return idx;
    idx = (idx + 1) & (kSlots - 1);
  }
  return static_cast<size_t>(-1);
}

const PreparedOp* PreparedOpCache::find(const OpKey& key) {
  if (!enabled_ || !key.valid()) return nullptr;
  const size_t idx = probe_slot(key);
  if (idx == static_cast<size_t>(-1)) return nullptr;
  Slot& s = slots_[idx];
  if (!s.used) {
    misses_.fetch_add(1, std::memory_order_relaxed);
    return nullptr;
  }
  hits_.fetch_add(1, std::memory_order_relaxed);
  s.op.last_use = ++use_counter_;
  return &s.op;
}

void PreparedOpCache::destroy_entry(Slot* slot) {
  if (slot == nullptr || !slot->used) return;
  if (slot->op.executor != nullptr) aclDestroyAclOpExecutor(slot->op.executor);
  // The private workspace is bump-allocated out of a slab and is never returned
  // individually; the slab is freed by clear().  arena_used_ therefore reports
  // the high-water of carved bytes, not a live-bytes figure.
  slot->used = false;
  slot->op = PreparedOp{};
  slot->key = OpKey{};
  if (entries_ > 0) --entries_;
}

void PreparedOpCache::evict_lru() {
  size_t best = static_cast<size_t>(-1);
  uint64_t oldest = UINT64_MAX;
  for (size_t i = 0; i < kSlots; ++i) {
    if (!slots_[i].used) continue;
    if (slots_[i].op.last_use < oldest) {
      oldest = slots_[i].op.last_use;
      best = i;
    }
  }
  if (best != static_cast<size_t>(-1)) {
    destroy_entry(&slots_[best]);
    evictions_.fetch_add(1, std::memory_order_relaxed);
  }
}

bool PreparedOpCache::insert(const OpKey& key, aclOpExecutor* executor, void* ws,
                             uint64_t ws_size, bool private_ws, std::string* err) {
  if (executor == nullptr) return set_error(err, "insert with a null executor");
  if (!enabled_ || !key.valid()) {
    return set_error(err, "prepared-executor cache is not accepting entries");
  }
  size_t idx = probe_slot(key);
  if (idx == static_cast<size_t>(-1)) {
    evict_lru();
    idx = probe_slot(key);
    if (idx == static_cast<size_t>(-1)) return set_error(err, "op-cache table is full");
  }
  Slot& s = slots_[idx];
  if (s.used) destroy_entry(&s);  // same key re-prepared after a drop
  if (entries_ >= capacity_) evict_lru();
  s.used = true;
  s.key = key;
  s.op.executor = executor;
  s.op.ws = ws;
  s.op.ws_size = ws_size;
  s.op.private_ws = private_ws;
  s.op.last_use = ++use_counter_;
  ++entries_;
  return true;
}

void PreparedOpCache::drop(const OpKey& key) {
  if (!key.valid()) return;
  const size_t idx = probe_slot(key);
  if (idx == static_cast<size_t>(-1)) return;
  if (slots_[idx].used && slots_[idx].key == key) destroy_entry(&slots_[idx]);
}

bool PreparedOpCache::grow_arena(size_t bytes, std::string* err) {
  if (arena_cap_ == 0) {
    size_t cap_mb = kOpCacheDefaultCapMb;
    const char* env = std::getenv("METAINFER_OP_CACHE_MB");
    if (env != nullptr && env[0] != '\0') {
      const long v = std::atol(env);
      if (v > 0) cap_mb = static_cast<size_t>(v);
    }
    arena_cap_ = cap_mb * 1024ull * 1024ull;
  }
  size_t slab = kOpCacheSlabBytes;
  if (bytes > slab) slab = (bytes + kOpCacheSlabBytes - 1) & ~(kOpCacheSlabBytes - 1);
  if (slab_bytes_ + slab > arena_cap_) {
    return set_error(err, "op-cache workspace arena is at its cap (" +
                              std::to_string(arena_cap_) + " bytes); the entry falls back to the "
                              "shared aclnn workspace");
  }
  DeviceBuffer buf;
  if (!buf.allocate(slab, "aclnn op-cache workspace slab", err)) return false;
  slabs_.push_back(std::move(buf));
  slab_bytes_ += slab;
  slab_used_ = 0;  // bytes carved out of the LAST slab
  return true;
}

bool PreparedOpCache::alloc_workspace(uint64_t bytes, void** out) {
  if (out == nullptr) return false;
  *out = nullptr;
  if (!enabled_) return false;
  if (bytes == 0) {
    // A zero-workspace op needs no private slab; the caller passes nullptr and
    // re-launches with (nullptr, 0), exactly as the eager path does.
    return true;
  }
  const size_t need = static_cast<size_t>((bytes + kOpCacheAlignment - 1) &
                                          ~(static_cast<size_t>(kOpCacheAlignment - 1)));
  if (slabs_.empty() || slab_used_ + need > slabs_.back().bytes()) {
    // Growing is best-effort: when the arena is capped out the caller keeps the
    // shared AclWorkspace, which is exactly the incumbent's memory behaviour.
    std::string err;
    if (!grow_arena(need, &err)) return false;
  }
  DeviceBuffer& slab = slabs_.back();
  if (slab_used_ + need > slab.bytes()) return false;
  *out = slab.byte_offset(slab_used_);
  slab_used_ += need;
  arena_used_ += need;
  if (arena_used_ > arena_peak_) arena_peak_ = arena_used_;
  return true;
}

void PreparedOpCache::clear() {
  for (size_t i = 0; i < kSlots; ++i) {
    if (slots_[i].used) destroy_entry(&slots_[i]);
  }
  entries_ = 0;
  for (DeviceBuffer& b : slabs_) b.free();
  slabs_.clear();
  slab_bytes_ = 0;
  slab_used_ = 0;
  arena_used_ = 0;
}

bool AclnnHandles::build_key(OpSiteId site, uint32_t attr, OpKey* out) const {
  if (out == nullptr) return false;
  *out = OpKey{};
  if (key_overflow_ || key_ops_.size() > OpKey::kMaxOps) return false;
  out->site = static_cast<uint16_t>(site);
  out->n_ops = static_cast<uint16_t>(key_ops_.size());
  // The site's explicit attribute hash is mixed with the hash of every aclScalar
  // this call created (eps, alpha, scale, ...), so a scalar-valued attribute can
  // never be lost from the key.
  out->attr_hash = op_attr_mix(attr, key_attr_);
  for (size_t i = 0; i < key_ops_.size(); ++i) out->ops[i] = key_ops_[i];
  return out->valid();
}

bool AclWorkspace::ensure(size_t bytes, std::string* err) {
  if (bytes <= buffer_.bytes() && buffer_.valid()) return true;
  size_t target = bytes < kInitialWorkspaceBytes ? kInitialWorkspaceBytes : bytes;
  target = (target + (1024 * 1024 - 1)) & ~(static_cast<size_t>(1024 * 1024 - 1));
  if (target > kMaxWorkspaceBytes) {
    return set_error(err, "aclnn workspace request too large: " + std::to_string(target));
  }
  if (!buffer_.allocate(target, "aclnn workspace", err)) return false;
  ++grow_count_;
  log_debug("aclnn workspace grown to " + std::to_string(target) + " bytes");
  return true;
}

}  // namespace metainfer
