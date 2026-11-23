#pragma once

#include <acl/acl.h>
#include <aclnn/acl_meta.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <thread>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "metainfer/status.hpp"

namespace metainfer {

// Iteration-10 W0.2: per-op-family launch histogram.  Fixed-size atomic
// counters, relaxed ordering, no allocation / mutex / string per launch, so the
// instrumentation costs nothing measurable and every "-N launches" claim can be
// MEASURED per family instead of derived from a launch inventory.
enum class OpFamily : uint16_t {
  kMm = 0,
  kBatchMatMul,
  kRmsNorm,
  kAddRmsNorm,
  kCast,
  kIndexSelect,
  kIndexCopy,
  kMuls,
  kSilu,
  kMul,
  kSoftmax,
  kAdd,
  kMaxDim,
  kArgMax,
  kAmax,
  kSwiGlu,
  kRopeSinCos,
  kMemcpy,
  kOther,
  kCount
};
const char* op_family_name(OpFamily family);

// Process-wide ACL context: aclInit / aclrtSetDevice / one aclrtStream.
// Exactly one instance exists; every op and memcpy in the framework binds to
// its stream so ordering is total without events.
//
// THREAD AFFINITY: the context implicitly created by aclrtSetDevice is bound
// to the CALLING thread only.  Any other thread that issues ACL work must call
// bind_to_current_thread() first, otherwise every device API fails with
// EE1018 "No valid context is bound to the current thread".  All threads share
// this one context and this one stream, which is what keeps the single-stream
// total ordering (and the shared Cube workspace exclusion) intact.
class AscendDevice {
 public:
  static AscendDevice& instance();

  bool initialize(int32_t device_id, std::string* err);
  void shutdown();

  bool ready() const { return ready_; }
  int32_t device_id() const { return device_id_; }
  aclrtStream stream() const { return stream_; }
  aclrtContext context() const { return context_; }
  const std::string& soc_name() const { return soc_name_; }
  bool mem_info(size_t* free_bytes, size_t* total_bytes, std::string* err) const;
  bool synchronize(std::string* err) const;

  // Binds this device's context to the CALLING thread.  MUST be called once at
  // the top of every thread that issues ACL work (e.g. HTTP worker threads).
  // Idempotent: re-binding the already-current context is a no-op, so it is
  // also safe to call per request.
  bool bind_to_current_thread(std::string* err) const;
  // Iteration-13 W8 (review Issue #5): a PURE HOST query (no ACL call, so it is
  // safe on a thread that holds no context) answering "did this thread bind the
  // ACL context?".  Used by the debug-only EE1018 guard in OpenAiApi: HTTP
  // workers must never be the bound thread, because generation happens only on
  // the scheduler-owner thread.
  bool current_thread_bound() const noexcept;

  // True two-phase aclnn launch counter (iteration-9 W0 instrumentation).
  // Incremented exactly once per successful aclnn launch (inside run_aclnn and
  // the few hand-rolled launch sites in ascend_ops.cpp); never reset except
  // explicitly.  Reported live by GET /v1/models.
  void note_launch(OpFamily family = OpFamily::kOther) noexcept {
    launch_count_.fetch_add(1, std::memory_order_relaxed);
    const uint16_t f = static_cast<uint16_t>(family);
    launch_hist_[f < static_cast<uint16_t>(OpFamily::kCount)
                    ? f
                    : static_cast<uint16_t>(OpFamily::kOther)]
        .fetch_add(1, std::memory_order_relaxed);
  }
  uint64_t launch_count() const noexcept { return launch_count_.load(std::memory_order_relaxed); }
  void reset_launch_count() noexcept { launch_count_.store(0, std::memory_order_relaxed); }
  // Iteration-13 A1-lite: cumulative host nanoseconds inside the two aclnn
  // phases, over the process lifetime (windowed by InferenceService::Start()).
  void note_prepare_ns(uint64_t ns) noexcept {
    prepare_ns_.fetch_add(ns, std::memory_order_relaxed);
  }
  void note_submit_ns(uint64_t ns) noexcept { submit_ns_.fetch_add(ns, std::memory_order_relaxed); }
  uint64_t prepare_ns_total() const noexcept { return prepare_ns_.load(std::memory_order_relaxed); }
  uint64_t submit_ns_total() const noexcept { return submit_ns_.load(std::memory_order_relaxed); }
  void reset_launch_timing() noexcept {
    prepare_ns_.store(0, std::memory_order_relaxed);
    submit_ns_.store(0, std::memory_order_relaxed);
  }
  // Copies the kCount per-family counters into `out` (process lifetime).
  void launch_hist_snapshot(uint64_t* out) const noexcept {
    for (uint16_t i = 0; i < static_cast<uint16_t>(OpFamily::kCount); ++i) {
      out[i] = launch_hist_[i].load(std::memory_order_relaxed);
    }
  }
  void reset_launch_counters() noexcept {
    reset_launch_count();
    for (uint16_t i = 0; i < static_cast<uint16_t>(OpFamily::kCount); ++i) {
      launch_hist_[i].store(0, std::memory_order_relaxed);
    }
  }

  AscendDevice(const AscendDevice&) = delete;
  AscendDevice& operator=(const AscendDevice&) = delete;

 private:
  AscendDevice() = default;
  ~AscendDevice();

  bool ready_ = false;
  int32_t device_id_ = -1;
  aclrtStream stream_ = nullptr;
  // The default context implicitly created by aclrtSetDevice.  Captured, never
  // destroyed: aclrtDestroyContext may not release a default context.
  aclrtContext context_ = nullptr;
  std::string soc_name_;
  std::atomic<uint64_t> launch_count_{0};
  std::atomic<uint64_t> launch_hist_[static_cast<size_t>(OpFamily::kCount)] = {};
  // Iteration-13 A1-lite: the two-phase aclnn host cost split.  `prepare_ns_`
  // accumulates the wall time inside aclnnXxxGetWorkspaceSize (op prototype +
  // shape inference + tiling) and `submit_ns_` the wall time inside
  // aclnnXxx (the launch/submit).  Relaxed atomics incremented exactly once per
  // launch on the hit and miss paths alike; no allocation, no key meaning
  // changed.  The residual (dispatch - prepare - submit) is the framework's own
  // host glue between launches and is reported, not hidden.
  std::atomic<uint64_t> prepare_ns_{0};
  std::atomic<uint64_t> submit_ns_{0};
  // Hash of the std::thread::id that currently holds the ACL context binding
  // (0 == none recorded).  Written by initialize() and bind_to_current_thread()
  // only; read by current_thread_bound() from any thread.
  std::atomic<uint64_t> bound_thread_hash_{0};
};

// RAII device allocation.  Owns exactly one aclrtMalloc'd block.
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { free(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept { *this = std::move(other); }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

  bool allocate(size_t bytes, const std::string& what, std::string* err);
  void free();

  void* ptr() const { return ptr_; }
  size_t bytes() const { return bytes_; }
  bool valid() const { return ptr_ != nullptr; }

  template <typename T>
  T* as() const { return static_cast<T*>(ptr_); }
  template <typename T>
  T* as_offset(size_t element_index) const {
    return reinterpret_cast<T*>(static_cast<unsigned char*>(ptr_) + element_index * sizeof(T));
  }
  unsigned char* byte_offset(size_t byte_index) const {
    return static_cast<unsigned char*>(ptr_) + byte_index;
  }

  bool upload(const void* host, size_t bytes, std::string* err) const;
  bool upload_async(const void* host, size_t bytes, std::string* err) const;
  bool download(void* host, size_t bytes, std::string* err) const;
  bool zero(std::string* err) const;

 private:
  void* ptr_ = nullptr;
  size_t bytes_ = 0;
};

// Logical aclTensor description: view dims, optional strides (element units,
// empty == contiguous), and the physical storage extent from `ptr`.
struct TensorView {
  void* ptr = nullptr;
  aclDataType dtype = ACL_FLOAT;
  std::vector<int64_t> dims;
  std::vector<int64_t> strides;    // empty => contiguous
  std::vector<int64_t> storage;    // physical extent, may be larger than dims
};

// ---------------------------------------------------------------------------
// Iteration-11 C4 (P0.1): aclnn prepared-executor cache.
//
// The measured host cost of one two-phase aclnn call on this box is ~13.5 us,
// and the served tick issues ~841 of them (iteration-10 measurement), i.e. the
// host dispatch alone is ~11.4 ms of the ~12.1 ms tick.  Almost all of that is
// inside `aclnnXxxGetWorkspaceSize`: it builds the op prototype, runs shape
// inference and computes the tiling.  NONE of it depends on the tensor
// *contents*, only on (op site, attributes, operand descriptors).
//
// CANN exposes the sanctioned way to pay it once: `aclSetAclOpExecutorRepeatable`
// (verified present in $ASCEND_HOME/include/aclnn/acl_meta.h:73) keeps the
// executor alive after the launch so it can be re-dispatched, and
// `aclDestroyAclOpExecutor` (:74) releases it.  The cache below keys an executor
// on a FIXED-SIZE POD descriptor of the call site, so a lookup performs zero
// allocations and zero string work.
//
// Safety (plan.md R1/R2/R4):
//   * the key includes every operand's data POINTER, dtype, view dims, strides
//     and storage extent, plus an attribute hash of every non-tensor argument
//     the site supplies -- two calls collide only if they are the same op on
//     the same buffers with the same attributes;
//   * each entry owns a PRIVATE workspace carved from a grow-only slab arena,
//     so a cached executor is always re-launched with the identical workspace
//     address it was first launched with;
//   * a cached launch that returns non-zero is dropped and retried ONCE through
//     the slow path;
//   * the whole mechanism is OPT-IN: iteration 12 ships the incumbent eager
//     two-phase path as the default because the cached route was proven
//     numerically wrong in iteration 11 (stale executors replayed against
//     operands whose shape/identity changed: `[6,1]` vs `[6]`, `[2,2,1,8]`
//     3-D input, garbage GatherV3 indices).  Only METAINFER_OP_CACHE=on
//     enables it, and only when the forked child probe `executor_reuse`
//     accepted reuse;
//   * eviction and clear() destroy the executor, so nothing outlives the ACL
//     teardown.
// ---------------------------------------------------------------------------

// Frozen for the iteration: one id per aclnn call site.  `kSiteCount` must stay
// last.  Values are published in the cache diagnostics, never renumbered.
enum class OpSiteId : uint16_t {
  kCastF32F16 = 1,
  kCastF16F32,
  kCastF32F16Strided,
  kCastContiguous,
  kIndexSelectEmbedding,
  kIndexSelectGather,
  kIndexSelectRows,
  kMmF16,
  kRmsNorm,
  kAddRmsNorm,
  kRopeSinCos,
  kBatchMatMul,
  kMuls,
  kAdd,
  kAddMask,
  kAddMaskExpanded,
  kAddMaskBroadcast,
  kSoftmax,
  kSoftmaxF16Out,
  kSilu,
  kSiluStrided,
  kMul,
  kMulStrided,
  kSwiGlu,
  kArgMax1D,
  kArgMaxRows,
  kMaxDimRows,
  kAmaxRows,
  kInplaceIndexCopy,
  kIndexPutImpl,
  // Iteration-13 A2/A4: appended BEFORE kSiteCount so no existing site id is
  // renumbered (the launch histogram and every executor key stay meaningful).
  kAddRmsNormF16Y,
  kSwiGluF16Out,
  kRopeSinCosF16Out,
  kInplaceIndexCopyMerged,
  kIndexSelectGatherMerged,
  kAddMaskPrefillExpanded,
  kSiteCount
};
const char* op_site_name(OpSiteId site);

// One operand descriptor.  POD only: no std::string, no std::vector, so the
// comparison is a fixed-length memcmp and the lookup allocates nothing.
struct OpKeyOperand {
  const void* ptr = nullptr;
  int32_t dtype = 0;
  uint8_t ndim = 0;
  uint8_t nstride = 0;
  uint8_t nstorage = 0;
  uint8_t pad = 0;
  int64_t dims[4] = {0, 0, 0, 0};
  int64_t strides[4] = {0, 0, 0, 0};
  int64_t storage[4] = {0, 0, 0, 0};
};

struct OpKey {
  static constexpr size_t kMaxOps = 6;
  static constexpr size_t kMaxDims = 4;
  uint16_t site = 0;
  uint16_t n_ops = 0;      // kMaxOps + 1 marks an un-cacheable site
  uint32_t attr_hash = 0;  // FNV-1a over scalars / attrs / non-tensor args
  OpKeyOperand ops[kMaxOps];
  bool valid() const { return site != 0 && n_ops > 0 && n_ops <= kMaxOps; }
  uint64_t hash() const;
  bool operator==(const OpKey& other) const;
};

// FNV-1a over the raw bytes of scalar attribute values.
uint32_t op_attr_fnv1a(uint32_t seed, const void* data, size_t bytes);
template <typename T>
inline uint32_t op_attr_mix(uint32_t seed, T value) {
  return op_attr_fnv1a(seed, &value, sizeof(T));
}

struct PreparedOp {
  aclOpExecutor* executor = nullptr;
  void* ws = nullptr;
  uint64_t ws_size = 0;
  uint64_t last_use = 0;
  bool private_ws = false;
};

class PreparedOpCache {
 public:
  PreparedOpCache() = default;
  ~PreparedOpCache();
  PreparedOpCache(const PreparedOpCache&) = delete;
  PreparedOpCache& operator=(const PreparedOpCache&) = delete;

  // False unless METAINFER_OP_CACHE=on explicitly opts in (and the child probe
  // accepted executor reuse, in which case the caller clears `disabled_reason`).
  bool enabled() const { return enabled_; }
  const char* route() const { return enabled_ ? "prepared_executor_reuse" : "eager"; }
  const std::string& disabled_reason() const { return disabled_reason_; }
  void set_enabled(bool on, const std::string& reason);

  // Hit refreshes the LRU stamp and returns the entry; nullptr on miss.
  const PreparedOp* find(const OpKey& key);
  // Carves a private workspace for `bytes` out of the slab arena (32-byte
  // aligned, grow-only).  Returns false when the arena is capped out, in which
  // case the caller must fall back to the shared AclWorkspace.
  bool alloc_workspace(uint64_t bytes, void** out);
  // Takes ownership of `executor` (already launched once) and of `ws`.
  bool insert(const OpKey& key, aclOpExecutor* executor, void* ws, uint64_t ws_size,
              bool private_ws, std::string* err);
  // After a failed cached launch: destroy the entry so the retry re-prepares.
  void drop(const OpKey& key);
  // aclDestroyAclOpExecutor for every entry + free every slab.
  void clear();

  size_t entries() const { return entries_; }
  size_t capacity() const { return capacity_; }
  uint64_t hits() const { return hits_.load(std::memory_order_relaxed); }
  uint64_t misses() const { return misses_.load(std::memory_order_relaxed); }
  uint64_t evictions() const { return evictions_.load(std::memory_order_relaxed); }
  double hit_rate() const {
    const uint64_t h = hits(), m = misses();
    return (h + m) == 0 ? 0.0 : static_cast<double>(h) / static_cast<double>(h + m);
  }
  size_t workspace_bytes() const { return arena_used_; }
  size_t workspace_peak_bytes() const { return arena_peak_; }

 private:
  struct Slot {
    bool used = false;
    OpKey key;
    PreparedOp op;
  };
  size_t probe_slot(const OpKey& key) const;
  void evict_lru();
  void destroy_entry(Slot* slot);
  bool grow_arena(size_t bytes, std::string* err);

  static constexpr size_t kCapacity = 8192;      // entries
  static constexpr size_t kSlots = kCapacity * 2;  // load factor 0.5
  std::vector<Slot> slots_{kSlots};
  size_t capacity_ = kCapacity;
  size_t entries_ = 0;
  uint64_t use_counter_ = 0;
  bool enabled_ = false;
  std::string disabled_reason_{"default: the incumbent two-phase path (prepare + launch per "
                               "call) is used for every aclnn op; set METAINFER_OP_CACHE=on to "
                               "opt into prepared-executor reuse"};

  // Grow-only device arena: 256 MiB slabs, bump-allocated at 32-byte alignment
  // (platform profile: memory.alignment_bytes = 32).
  std::vector<DeviceBuffer> slabs_;
  size_t slab_bytes_ = 0;
  size_t slab_used_ = 0;
  size_t arena_used_ = 0;
  size_t arena_peak_ = 0;
  size_t arena_cap_ = 0;

  std::atomic<uint64_t> hits_{0};
  std::atomic<uint64_t> misses_{0};
  std::atomic<uint64_t> evictions_{0};
};

// Process singleton.  The hot path (find/insert) is owner-thread only; the
// counters are relaxed atomics so an HTTP thread may read them at /v1/models.
PreparedOpCache& op_cache();

// Owns the aclTensor / aclScalar handles created for a single aclnn call and
// destroys them exactly once when the call site goes out of scope.
//
// Iteration-11 C4: it ALSO records a fixed-size POD descriptor of every tensor
// and scalar it created, which is exactly the operand part of the OpKey.  A call
// site therefore supplies only (site id, non-tensor attribute hash).
class AclnnHandles {
 public:
  ~AclnnHandles();
  aclTensor* tensor(const TensorView& view);
  aclTensor* tensor(const TensorView& view, const std::vector<int64_t>& dims_override,
                    const std::vector<int64_t>& strides_override);
  aclScalar* scalar_f32(float value);
  aclScalar* scalar_f64(double value);

  // Key checkpointing: a site that retries a prepare with a different rstd
  // shape (RmsNorm / AddRmsNorm) truncates the recorded operands back to the
  // mark so the failed attempt's tensor does not pollute the key.
  size_t key_mark() const { return key_ops_.size(); }
  void key_truncate(size_t mark) {
    if (mark < key_ops_.size()) key_ops_.resize(mark);
  }
  // Fills `out` from the recorded operands plus (site, attr).  Returns false
  // when the site is not cacheable (too many operands, too many dims, or the
  // cache is disabled), in which case the caller runs the eager path.
  bool build_key(OpSiteId site, uint32_t attr, OpKey* out) const;

  AclnnHandles(const AclnnHandles&) = delete;
  AclnnHandles& operator=(const AclnnHandles&) = delete;
  AclnnHandles() = default;

 private:
  std::vector<const aclTensor*> tensors_;
  std::vector<const aclScalar*> scalars_;
  std::vector<void*> scalar_storage_;
  std::vector<OpKeyOperand> key_ops_;
  uint32_t key_attr_ = 2166136261u;
  bool key_overflow_ = false;
};

// Single shared aclnn workspace with a high-water mark.  Grows only when an op
// asks for more than currently held; steady-state forward does not reallocate.
class AclWorkspace {
 public:
  ~AclWorkspace() { buffer_.free(); }
  bool ensure(size_t bytes, std::string* err);
  void* ptr() const { return buffer_.ptr(); }
  size_t bytes() const { return buffer_.bytes(); }
  size_t grow_count() const { return grow_count_; }

 private:
  DeviceBuffer buffer_;
  size_t grow_count_ = 0;
};

// Iteration-11 C4: the keyed two-phase launch.  Hit path = one
// `launch(entry.ws, entry.ws_size, entry.executor, stream)` plus ONE
// note_launch(); miss path = today's behaviour followed by
// aclSetAclOpExecutorRepeatable + insert.  A non-zero status from a cached
// launch drops the entry and retries once through the slow path.
template <typename PrepareFn, typename LaunchFn>
bool run_aclnn_keyed(AclWorkspace* ws, const AclnnHandles* h, OpSiteId site, uint32_t attr,
                     PrepareFn prepare, LaunchFn launch, const char* op_name, std::string* err,
                     OpFamily family = OpFamily::kOther, aclnnStatus* prep_status_out = nullptr) {
  PreparedOpCache& cache = op_cache();
  OpKey key;
  const bool keyed = cache.enabled() && h != nullptr && h->build_key(site, attr, &key);
  if (keyed) {
    const PreparedOp* hit = cache.find(key);
    if (hit != nullptr) {
      const aclOpExecutor* ex = hit->executor;
      void* hws = hit->ws;
      const uint64_t hsize = hit->ws_size;
      const aclnnStatus st = launch(hws, hsize, const_cast<aclOpExecutor*>(ex),
                                    AscendDevice::instance().stream());
      if (st == ACL_SUCCESS) {
        AscendDevice::instance().note_launch(family);
        return true;
      }
      // A cached launch that fails is never retried from the cache: drop it and
      // fall through to a fresh prepare exactly once.
      cache.drop(key);
      log_warn(std::string("cached aclnn launch failed for ") + op_name + " (status=" +
               std::to_string(st) + "); dropped the entry and re-preparing");
    }
  }
  uint64_t workspace_size = 0;
  aclOpExecutor* executor = nullptr;
  // Iteration-13 A1-lite: one steady_clock pair around each aclnn phase.  Two
  // extra clock reads per launch (~40 ns) against a measured ~8 us per launch.
  const auto t_prep0 = std::chrono::steady_clock::now();
  const aclnnStatus prep_status = prepare(&workspace_size, &executor);
  AscendDevice::instance().note_prepare_ns(
      static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - t_prep0)
                                .count()));
  if (prep_status_out != nullptr) *prep_status_out = prep_status;
  if (prep_status != ACL_SUCCESS) {
    return set_error(err, std::string("aclnn prepare failed for ") + op_name +
                              " (status=" + std::to_string(prep_status) + ")");
  }
  if (!ws->ensure(static_cast<size_t>(workspace_size), err)) {
    return false;
  }
  void* launch_ws = ws->ptr();
  bool private_ws = false;
  bool repeatable = false;
  if (keyed) {
    // Mark the executor repeatable BEFORE the launch so the launch does not
    // destroy it, and give it a PRIVATE workspace so every later re-launch uses
    // the identical workspace address it was first launched with.
    void* priv = nullptr;
    if (cache.alloc_workspace(workspace_size, &priv)) {
      launch_ws = priv;
      private_ws = true;
    }
    repeatable = (aclSetAclOpExecutorRepeatable(executor) == ACL_SUCCESS);
  }
  const auto t_sub0 = std::chrono::steady_clock::now();
  const aclnnStatus launch_status =
      launch(launch_ws, workspace_size, executor, AscendDevice::instance().stream());
  AscendDevice::instance().note_submit_ns(
      static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - t_sub0)
                                .count()));
  if (launch_status != ACL_SUCCESS) {
    return set_error(err, std::string("aclnn launch failed for ") + op_name +
                              " (status=" + std::to_string(launch_status) + ")");
  }
  AscendDevice::instance().note_launch(family);
  if (keyed && repeatable) {
    std::string ierr;
    if (!cache.insert(key, executor, launch_ws, workspace_size, private_ws, &ierr)) {
      aclDestroyAclOpExecutor(executor);
    }
  } else if (repeatable) {
    aclDestroyAclOpExecutor(executor);
  }
  return true;
}

// Runs one two-phase aclnn op: query workspace, launch, and translate any
// non-zero status into a readable error naming the op.
template <typename PrepareFn, typename LaunchFn>
bool run_aclnn(AclWorkspace* ws, PrepareFn prepare, LaunchFn launch, const char* op_name,
               std::string* err, OpFamily family = OpFamily::kOther) {
  uint64_t workspace_size = 0;
  aclOpExecutor* executor = nullptr;
  const auto t_prep0 = std::chrono::steady_clock::now();
  const aclnnStatus prep_status = prepare(&workspace_size, &executor);
  AscendDevice::instance().note_prepare_ns(
      static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - t_prep0)
                                .count()));
  if (prep_status != ACL_SUCCESS) {
    return set_error(err, std::string("aclnn prepare failed for ") + op_name +
                              " (status=" + std::to_string(prep_status) + ")");
  }
  if (!ws->ensure(static_cast<size_t>(workspace_size), err)) {
    return false;
  }
  const auto t_sub0 = std::chrono::steady_clock::now();
  const aclnnStatus launch_status = launch(ws->ptr(), workspace_size, executor,
                                           AscendDevice::instance().stream());
  AscendDevice::instance().note_submit_ns(
      static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - t_sub0)
                                .count()));
  if (launch_status != ACL_SUCCESS) {
    return set_error(err, std::string("aclnn launch failed for ") + op_name +
                               " (status=" + std::to_string(launch_status) + ")");
  }
  AscendDevice::instance().note_launch(family);
  return true;
}

const char* acl_error_string(aclError code);

}  // namespace metainfer
