#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "metainfer/ascend_device.hpp"
#include "metainfer/qwen3_config.hpp"
#include "metainfer/status.hpp"

namespace metainfer {

// ---------------------------------------------------------------------------
// Paged KV cache (paged_kv_cache.md).
//
// One fixed FP16 physical block pool per tensor (K and V), layer-major:
//
//   pool[tensor][layer][physical_block][block_offset][kv_head][dim]
//
// A sequence owns a *block table*: logical block j -> physical block index.
// Physical blocks of one sequence are never required to be contiguous, and two
// sequences never share a block (no prefix cache / copy-on-write this version).
//
// Capacity (`reserved` blocks) and logical length (`committed_tokens`) are
// separate: capacity is attached by a Reserve/Commit transaction, the logical
// length only advances after a successful, stream-synchronised model step.
//
// Single owner thread: only the scheduler-owner thread mutates this object.
// No aclrtMalloc / aclrtFree happens after Create().
// ---------------------------------------------------------------------------

using SequenceId = uint64_t;  // 0 == invalid/reserved
constexpr SequenceId kInvalidSequenceId = 0;

enum class KvDType { kFp16 = 0 };
enum class KvCapacityPolicy { kFullContextPerRequest = 0, kSharedTokenBudget = 1 };

const char* kv_dtype_name(KvDType dtype);
const char* kv_capacity_policy_name(KvCapacityPolicy policy);
int64_t kv_dtype_bytes(KvDType dtype);

struct PagedKvConfig {
  int64_t num_layers = 0;
  int64_t num_blocks = 0;
  int64_t block_size_tokens = 0;
  int64_t num_kv_heads = 0;
  int64_t head_dim = 0;
  int64_t max_context_tokens = 0;
  int64_t max_active_requests = 0;
  KvDType dtype = KvDType::kFp16;
  KvCapacityPolicy policy = KvCapacityPolicy::kFullContextPerRequest;

  int64_t block_elements() const;   // block_size*Nkv*D
  int64_t block_bytes() const;      // block_elements * dtype_bytes
  int64_t layer_pool_bytes() const;  // num_blocks * block_bytes
  int64_t pool_bytes() const;       // 2(K,V) * num_layers * layer_pool_bytes
  int64_t bytes_per_token() const;  // 2 * num_layers * Nkv * D * dtype_bytes
  int64_t blocks_for_tokens(int64_t tokens) const;  // ceil
  int64_t blocks_per_full_context_request() const;
  int64_t max_total_cached_tokens() const;
  int64_t guaranteed_full_context_requests() const;

  // Checked arithmetic + free-HBM budget check.  Never relies on aclrtMalloc
  // failing as the capacity validation.
  Status Validate(size_t free_hbm_bytes) const;

  // Frozen resource contract -> config.  full_context_per_request:
  //   blocks_per_request = ceil(max_context/block_size)
  //   num_blocks         = blocks_per_request * max_active_requests
  static PagedKvConfig FromContract(const Qwen3Config& model, int64_t max_context_tokens,
                                    int64_t block_size_tokens, int64_t max_active_requests,
                                    KvCapacityPolicy policy, int64_t shared_token_budget);
};

struct BlockHandle {
  int32_t index = -1;
  uint64_t generation = 0;

  bool operator==(const BlockHandle& o) const {
    return index == o.index && generation == o.generation;
  }
};

struct SequenceKvState {
  SequenceId id = 0;
  std::vector<BlockHandle> blocks;
  int64_t committed_tokens = 0;

  int64_t reserved_tokens(int64_t block_size) const {
    return static_cast<int64_t>(blocks.size()) * block_size;
  }
};

// Immutable snapshot handed to the batch assembler and back to ReleaseSequence.
struct SequenceKvView {
  SequenceId id = 0;
  std::vector<BlockHandle> blocks;
  int64_t committed_tokens = 0;
};

struct SequenceReservationRequest {
  SequenceId id = 0;
  int64_t additional_tokens = 0;
};

struct SequenceAdvance {
  SequenceId id = 0;
  int64_t tokens = 0;
};

// Move-only, single-consumption capacity transaction.
class KvReservation {
 public:
  KvReservation() = default;
  KvReservation(KvReservation&& other) noexcept { *this = std::move(other); }
  KvReservation& operator=(KvReservation&& other) noexcept;
  KvReservation(const KvReservation&) = delete;
  KvReservation& operator=(const KvReservation&) = delete;

  SequenceId id() const { return id_; }
  uint64_t transaction_id() const { return transaction_id_; }
  const std::vector<BlockHandle>& blocks() const { return blocks_; }
  bool consumed() const { return consumed_; }
  bool empty() const { return blocks_.empty(); }

 private:
  friend class PagedKvCache;
  friend class KvReservationBatch;
  SequenceId id_ = 0;
  uint64_t transaction_id_ = 0;
  std::vector<BlockHandle> blocks_;
  bool consumed_ = false;
};

class KvReservationBatch {
 public:
  KvReservationBatch() = default;
  KvReservationBatch(KvReservationBatch&& other) noexcept { *this = std::move(other); }
  KvReservationBatch& operator=(KvReservationBatch&& other) noexcept;
  KvReservationBatch(const KvReservationBatch&) = delete;
  KvReservationBatch& operator=(const KvReservationBatch&) = delete;

  size_t size() const { return reservations_.size(); }
  bool empty() const { return reservations_.empty(); }
  const std::vector<KvReservation>& reservations() const { return reservations_; }
  std::vector<KvReservation>& mutable_reservations() { return reservations_; }
  int64_t total_blocks() const;

 private:
  friend class PagedKvCache;
  std::vector<KvReservation> reservations_;
};

class PagedKvCache {
 public:
  PagedKvCache() = default;
  ~PagedKvCache() = default;
  PagedKvCache(const PagedKvCache&) = delete;
  PagedKvCache& operator=(const PagedKvCache&) = delete;

  // Allocates the two FP16 pools and zeroes them once.  Mandatory zeroing:
  // stale FP16 garbage could decode to Inf/NaN and poison a masked softmax.
  Status Create(const PagedKvConfig& config);
  bool created() const { return created_; }
  const PagedKvConfig& config() const { return config_; }

  // ---- capacity transactions ------------------------------------------------
  Status Reserve(SequenceId id, int64_t additional_tokens, KvReservation* out);
  Status Commit(KvReservation&& reservation);
  Status Rollback(KvReservation&& reservation);
  Status ReserveBatch(const std::vector<SequenceReservationRequest>& requests,
                      KvReservationBatch* out);
  Status CommitBatch(KvReservationBatch&& batch);
  Status RollbackBatch(KvReservationBatch&& batch);

  // ---- logical length -------------------------------------------------------
  Status Advance(SequenceId id, int64_t tokens);
  Status AdvanceBatch(const std::vector<SequenceAdvance>& advances);  // validate-all-then-update

  // ---- views / release ------------------------------------------------------
  Status ViewSequence(SequenceId id, SequenceKvView* out) const;
  // Cheap queries that do not copy the block table.
  Status CommittedTokens(SequenceId id, int64_t* out) const;
  Status NeededBlocks(SequenceId id, int64_t additional_tokens, int64_t* out) const;
  bool Exists(SequenceId id) const;
  // The owning stream must already be synchronised by the caller.
  Status ReleaseSequence(const SequenceKvView& view);
  // Force-release by id (error/cancel/shutdown path); bumps generations too.
  Status ReleaseSequenceById(SequenceId id);
  void ReleaseAll();

  // ---- device access --------------------------------------------------------
  uint16_t* key_pool(int64_t layer);
  uint16_t* value_pool(int64_t layer);
  const uint16_t* key_pool(int64_t layer) const;
  const uint16_t* value_pool(int64_t layer) const;
  void* key_pool_base() { return key_pool(0); }
  void* value_pool_base() { return value_pool(0); }
  int64_t layer_pool_elements() const;  // num_blocks * block_elements
  int64_t layer_block_stride() const;   // block_elements per physical block
  // Iteration-13 A4: true iff, for EVERY layer, this layer's V plane starts
  // exactly one layer-pool after its K plane, i.e. the per-layer pair
  // {key_pool(l), value_pool(l)} is one contiguous [2*pool_rows, row_elems]
  // region.  Only then may the merged scatter/gather view the pool as
  // [2*pool_rows, row_elems] based at key_pool(l).  Computed from the real
  // pointers, never assumed: with two separate plane allocations it is false
  // and the incumbent per-plane routes stay served.
  bool planes_adjacent() const;
  // Number of rows in ONE plane of one layer (num_blocks * block_size_tokens).
  int64_t plane_rows() const;

  // ---- metrics / evidence ---------------------------------------------------
  size_t total_blocks() const { return static_cast<size_t>(config_.num_blocks); }
  size_t free_blocks() const { return free_list_.size(); }
  size_t reserved_blocks() const { return reserved_blocks_; }
  size_t attached_blocks() const;
  size_t active_sequences() const { return states_.size(); }
  size_t high_water_blocks() const { return high_water_blocks_; }
  int64_t pool_bytes() const { return config_.pool_bytes(); }
  int64_t bytes_per_token() const { return config_.bytes_per_token(); }
  int64_t block_size() const { return config_.block_size_tokens; }
  int64_t max_total_cached_tokens() const { return config_.max_total_cached_tokens(); }
  int64_t guaranteed_full_context_requests() const {
    return config_.guaranteed_full_context_requests();
  }
  uint64_t allocation_count() const { return allocation_count_; }
  uint64_t transaction_count() const { return next_transaction_id_; }
  uint64_t release_count() const { return release_count_; }

  // free + reserved + attached == total, no duplicate block index in the free
  // list, every attached block index in range and unique.
  Status CheckInvariants() const;

 private:
  struct Pending {
    SequenceId id = 0;
    std::vector<BlockHandle> blocks;
  };

  int64_t needed_blocks_for(SequenceId id, int64_t additional_tokens, Status* err) const;
  void return_blocks(const std::vector<BlockHandle>& blocks);  // reverse acquisition order
  void update_high_water();

  PagedKvConfig config_;
  bool created_ = false;
  // Iteration-13 A4: ONE device allocation holds both planes, layer-interleaved:
  //   pool_[ 2l     * layer_pool_elements , (2l+1) * layer_pool_elements ) = K(l)
  //   pool_[ (2l+1) * layer_pool_elements , (2l+2) * layer_pool_elements ) = V(l)
  // so for every layer l the pair {key_pool(l), value_pool(l)} is ONE contiguous
  // [2*plane_rows, row_elems] region and a single index_copy / index_select can
  // scatter/gather K and V together.  This is pure address arithmetic: the
  // per-plane block layout [num_blocks, block_size, Nkv, D] row-major, every
  // frozen capacity number and every stored KV value are byte-identical to the
  // iteration-12 two-allocation layout.
  DeviceBuffer pool_;
  std::vector<int32_t> free_list_;         // LIFO for deterministic reuse
  std::vector<uint64_t> generations_;      // per physical block
  std::unordered_map<SequenceId, SequenceKvState> states_;
  std::unordered_map<uint64_t, Pending> pending_;
  std::unordered_set<SequenceId> pending_sequences_;
  size_t reserved_blocks_ = 0;
  size_t high_water_blocks_ = 0;
  uint64_t next_transaction_id_ = 1;
  uint64_t allocation_count_ = 0;
  uint64_t release_count_ = 0;
};

}  // namespace metainfer
