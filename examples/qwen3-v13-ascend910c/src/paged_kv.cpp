#include "metainfer/paged_kv.hpp"

#include <acl/acl.h>

#include <algorithm>
#include <limits>

namespace metainfer {

namespace {

constexpr int64_t kInt64Max = std::numeric_limits<int64_t>::max();

// Checked multiplication: returns false on overflow.
bool cmul(int64_t a, int64_t b, int64_t* out) {
  if (a == 0 || b == 0) {
    *out = 0;
    return true;
  }
  if (a > 0 && b > 0 && a > kInt64Max / b) return false;
  if (a < 0 && b < 0 && a < kInt64Max / b) return false;
  if ((a > 0 && b < 0 && b < -kInt64Max / a) || (a < 0 && b > 0 && a < -kInt64Max / b)) {
    return false;
  }
  *out = a * b;
  return true;
}

bool cadd(int64_t a, int64_t b, int64_t* out) {
  if (b > 0 && a > kInt64Max - b) return false;
  if (b < 0 && a < -kInt64Max - b) return false;
  *out = a + b;
  return true;
}

Status invalid(const std::string& msg) {
  return Status::Make(StatusCode::kInvalidArgument, msg);
}

}  // namespace

const char* kv_dtype_name(KvDType dtype) {
  switch (dtype) {
    case KvDType::kFp16: return "fp16";
  }
  return "unknown";
}

const char* kv_capacity_policy_name(KvCapacityPolicy policy) {
  switch (policy) {
    case KvCapacityPolicy::kFullContextPerRequest: return "full_context_per_request";
    case KvCapacityPolicy::kSharedTokenBudget: return "shared_token_budget";
  }
  return "unknown";
}

int64_t kv_dtype_bytes(KvDType dtype) {
  switch (dtype) {
    case KvDType::kFp16: return 2;
  }
  return 0;
}

int64_t PagedKvConfig::block_elements() const {
  return block_size_tokens * num_kv_heads * head_dim;
}
int64_t PagedKvConfig::block_bytes() const { return block_elements() * kv_dtype_bytes(dtype); }
int64_t PagedKvConfig::layer_pool_bytes() const { return num_blocks * block_bytes(); }
int64_t PagedKvConfig::pool_bytes() const { return 2 * num_layers * layer_pool_bytes(); }
int64_t PagedKvConfig::bytes_per_token() const {
  return 2 * num_layers * num_kv_heads * head_dim * kv_dtype_bytes(dtype);
}
int64_t PagedKvConfig::blocks_for_tokens(int64_t tokens) const {
  if (tokens <= 0 || block_size_tokens <= 0) return 0;
  return (tokens + block_size_tokens - 1) / block_size_tokens;
}
int64_t PagedKvConfig::blocks_per_full_context_request() const {
  return blocks_for_tokens(max_context_tokens);
}
int64_t PagedKvConfig::max_total_cached_tokens() const {
  return num_blocks * block_size_tokens;
}
int64_t PagedKvConfig::guaranteed_full_context_requests() const {
  const int64_t per = blocks_per_full_context_request();
  if (per <= 0) return 0;
  return std::min<int64_t>(max_active_requests, num_blocks / per);
}

Status PagedKvConfig::Validate(size_t free_hbm_bytes) const {
  if (num_layers <= 0 || num_blocks <= 0 || block_size_tokens <= 0 || num_kv_heads <= 0 ||
      head_dim <= 0 || max_context_tokens <= 0 || max_active_requests <= 0) {
    return invalid("PagedKvConfig has a non-positive dimension (layers=" +
                   std::to_string(num_layers) + " blocks=" + std::to_string(num_blocks) +
                   " block_size=" + std::to_string(block_size_tokens) +
                   " kv_heads=" + std::to_string(num_kv_heads) +
                   " head_dim=" + std::to_string(head_dim) +
                   " max_context=" + std::to_string(max_context_tokens) +
                   " max_active=" + std::to_string(max_active_requests) + ")");
  }
  if (dtype != KvDType::kFp16) return invalid("only fp16 KV is supported by this build");
  int64_t elems = 0, bytes = 0, layer_bytes = 0, pool = 0, tmp = 0;
  if (!cmul(block_size_tokens, num_kv_heads, &tmp) || !cmul(tmp, head_dim, &elems)) {
    return Status::Make(StatusCode::kOutOfRange, "block element count overflows int64");
  }
  if (!cmul(elems, kv_dtype_bytes(dtype), &bytes)) {
    return Status::Make(StatusCode::kOutOfRange, "block byte count overflows int64");
  }
  if (!cmul(num_blocks, bytes, &layer_bytes)) {
    return Status::Make(StatusCode::kOutOfRange, "layer pool byte count overflows int64");
  }
  if (!cmul(2 * num_layers, layer_bytes, &pool)) {
    return Status::Make(StatusCode::kOutOfRange, "pool byte count overflows int64");
  }
  // Block index must stay inside the int32 range used by the device metadata.
  if (num_blocks > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    return Status::Make(StatusCode::kOutOfRange, "num_blocks exceeds the int32 block index range");
  }
  if (blocks_per_full_context_request() <= 0) {
    return invalid("max_context_tokens does not fit a single block table");
  }
  if (policy == KvCapacityPolicy::kFullContextPerRequest) {
    const int64_t required = blocks_per_full_context_request() * max_active_requests;
    if (!cmul(blocks_per_full_context_request(), max_active_requests, &tmp) || tmp > num_blocks) {
      return invalid("full_context_per_request needs " + std::to_string(required) +
                     " blocks but only " + std::to_string(num_blocks) + " are configured");
    }
  }
  if (guaranteed_full_context_requests() < max_active_requests) {
    return invalid("pool cannot guarantee " + std::to_string(max_active_requests) +
                   " full-context requests simultaneously");
  }
  if (static_cast<uint64_t>(pool) > free_hbm_bytes) {
    return Status::Make(StatusCode::kResourceExhausted,
                        "paged KV pool needs " + std::to_string(pool) +
                            " bytes but only " + std::to_string(free_hbm_bytes) + " are free");
  }
  return Status::Ok();
}

PagedKvConfig PagedKvConfig::FromContract(const Qwen3Config& model, int64_t max_context_tokens,
                                          int64_t block_size_tokens, int64_t max_active_requests,
                                          KvCapacityPolicy policy, int64_t shared_token_budget) {
  PagedKvConfig c;
  c.num_layers = model.num_layers;
  c.num_kv_heads = model.num_kv_heads;
  c.head_dim = model.head_dim;
  c.block_size_tokens = block_size_tokens;
  c.max_context_tokens = max_context_tokens;
  c.max_active_requests = max_active_requests;
  c.dtype = KvDType::kFp16;
  c.policy = policy;
  const int64_t per_request = c.blocks_for_tokens(max_context_tokens);
  if (policy == KvCapacityPolicy::kFullContextPerRequest) {
    c.num_blocks = per_request * max_active_requests;
  } else {
    c.num_blocks = c.blocks_for_tokens(shared_token_budget > 0 ? shared_token_budget
                                                                : per_request * max_active_requests);
  }
  return c;
}

// ---------------------------------------------------------------------------

KvReservation& KvReservation::operator=(KvReservation&& other) noexcept {
  if (this != &other) {
    id_ = other.id_;
    transaction_id_ = other.transaction_id_;
    blocks_ = std::move(other.blocks_);
    consumed_ = other.consumed_;
    other.id_ = 0;
    other.transaction_id_ = 0;
    other.consumed_ = true;  // a moved-from reservation can never be consumed
  }
  return *this;
}

KvReservationBatch& KvReservationBatch::operator=(KvReservationBatch&& other) noexcept {
  if (this != &other) {
    reservations_ = std::move(other.reservations_);
    other.reservations_.clear();
  }
  return *this;
}

int64_t KvReservationBatch::total_blocks() const {
  int64_t n = 0;
  for (const KvReservation& r : reservations_) n += static_cast<int64_t>(r.blocks_.size());
  return n;
}

// ---------------------------------------------------------------------------

Status PagedKvCache::Create(const PagedKvConfig& config) {
  if (created_) return invalid("PagedKvCache::Create called twice");
  size_t free_bytes = 0, total_bytes = 0;
  std::string err;
  if (!AscendDevice::instance().mem_info(&free_bytes, &total_bytes, &err)) {
    return Status::Make(StatusCode::kBackendError, "HBM query failed: " + err);
  }
  Status st = config.Validate(free_bytes);
  if (!st.ok()) return st;

  config_ = config;
  // Iteration-13 A4: ONE interleaved allocation of config_.pool_bytes() (the same
  // total the resource contract freezes: 7516192768 bytes) instead of two
  // per-plane allocations.  pool_bytes() is already the two-plane total.
  const size_t pool_bytes = static_cast<size_t>(config_.pool_bytes());
  if (!pool_.allocate(pool_bytes, "paged KV pool (layer-interleaved K|V)", &err)) {
    return Status::Make(StatusCode::kBackendError, err);
  }
  if (!pool_.zero(&err)) {
    pool_.free();
    return Status::Make(StatusCode::kBackendError, "KV pool zeroing failed: " + err);
  }
  allocation_count_ = 1;

  free_list_.clear();
  free_list_.reserve(static_cast<size_t>(config_.num_blocks));
  for (int64_t b = config_.num_blocks - 1; b >= 0; --b) {
    free_list_.push_back(static_cast<int32_t>(b));
  }
  generations_.assign(static_cast<size_t>(config_.num_blocks), 0);
  states_.clear();
  pending_.clear();
  pending_sequences_.clear();
  reserved_blocks_ = 0;
  high_water_blocks_ = 0;
  next_transaction_id_ = 1;
  release_count_ = 0;
  created_ = true;
  return Status::Ok();
}

int64_t PagedKvCache::layer_pool_elements() const {
  return config_.num_blocks * config_.block_elements();
}
int64_t PagedKvCache::layer_block_stride() const { return config_.block_elements(); }

int64_t PagedKvCache::plane_rows() const {
  return static_cast<int64_t>(config_.num_blocks) * config_.block_size_tokens;
}

bool PagedKvCache::planes_adjacent() const {
  if (!created_) return false;
  const int64_t lpe = layer_pool_elements();
  if (lpe <= 0) return false;
  for (int64_t l = 0; l < config_.num_layers; ++l) {
    const uint16_t* k = key_pool(l);
    const uint16_t* v = value_pool(l);
    if (k == nullptr || v == nullptr) return false;
    if (v != k + static_cast<size_t>(lpe)) return false;
  }
  return true;
}

uint16_t* PagedKvCache::key_pool(int64_t layer) {
  // Layer-interleaved: K(l) starts at element 2l * layer_pool_elements.
  return pool_.as_offset<uint16_t>(2ull * static_cast<size_t>(layer) *
                                   static_cast<size_t>(layer_pool_elements()));
}
uint16_t* PagedKvCache::value_pool(int64_t layer) {
  // V(l) immediately follows K(l), at element (2l+1) * layer_pool_elements.
  return pool_.as_offset<uint16_t>((2ull * static_cast<size_t>(layer) + 1ull) *
                                   static_cast<size_t>(layer_pool_elements()));
}
const uint16_t* PagedKvCache::key_pool(int64_t layer) const {
  return const_cast<PagedKvCache*>(this)->key_pool(layer);
}
const uint16_t* PagedKvCache::value_pool(int64_t layer) const {
  return const_cast<PagedKvCache*>(this)->value_pool(layer);
}

size_t PagedKvCache::attached_blocks() const {
  size_t n = 0;
  for (const auto& kv : states_) n += kv.second.blocks.size();
  return n;
}

int64_t PagedKvCache::needed_blocks_for(SequenceId id, int64_t additional_tokens,
                                        Status* err) const {
  if (id == kInvalidSequenceId) {
    *err = invalid("sequence id 0 is reserved");
    return -1;
  }
  if (additional_tokens <= 0) {
    *err = invalid("additional_tokens must be > 0 (got " + std::to_string(additional_tokens) +
                   ") for sequence " + std::to_string(id));
    return -1;
  }
  int64_t committed = 0;
  int64_t current_blocks = 0;
  const auto it = states_.find(id);
  if (it != states_.end()) {
    committed = it->second.committed_tokens;
    current_blocks = static_cast<int64_t>(it->second.blocks.size());
  }
  int64_t target = 0;
  if (!cadd(committed, additional_tokens, &target)) {
    *err = Status::Make(StatusCode::kOutOfRange, "token count overflow on reserve");
    return -1;
  }
  const int64_t target_blocks = config_.blocks_for_tokens(target);
  return std::max<int64_t>(0, target_blocks - current_blocks);
}

void PagedKvCache::return_blocks(const std::vector<BlockHandle>& blocks) {
  // Reverse acquisition order keeps reuse deterministic for tests and for any
  // future multi-rank replication.
  for (size_t i = blocks.size(); i-- > 0;) {
    const int32_t idx = blocks[i].index;
    if (idx < 0 || idx >= config_.num_blocks) continue;
    free_list_.push_back(idx);
  }
}

void PagedKvCache::update_high_water() {
  const size_t attached = attached_blocks();
  if (attached > high_water_blocks_) high_water_blocks_ = attached;
}

Status PagedKvCache::Reserve(SequenceId id, int64_t additional_tokens, KvReservation* out) {
  if (!created_) return invalid("Reserve on a cache that was never created");
  if (out == nullptr) return invalid("Reserve needs an output reservation");
  if (pending_sequences_.count(id) != 0) {
    return invalid("sequence " + std::to_string(id) + " already has a pending reservation");
  }
  Status err = Status::Ok();
  const int64_t needed = needed_blocks_for(id, additional_tokens, &err);
  if (needed < 0) return err;
  if (needed > static_cast<int64_t>(free_list_.size())) {
    return Status::Make(StatusCode::kResourceExhausted,
                        "sequence " + std::to_string(id) + " needs " + std::to_string(needed) +
                            " blocks but only " + std::to_string(free_list_.size()) + " are free");
  }
  KvReservation r;
  r.id_ = id;
  r.blocks_.reserve(static_cast<size_t>(needed));
  for (int64_t i = 0; i < needed; ++i) {
    const int32_t index = free_list_.back();
    free_list_.pop_back();
    r.blocks_.push_back(BlockHandle{index, generations_[static_cast<size_t>(index)]});
  }
  r.transaction_id_ = next_transaction_id_++;
  pending_.emplace(r.transaction_id_, Pending{id, r.blocks_});
  pending_sequences_.insert(id);
  reserved_blocks_ += r.blocks_.size();
  r.consumed_ = false;
  *out = std::move(r);
  return Status::Ok();
}

Status PagedKvCache::Commit(KvReservation&& reservation) {
  if (!created_) return invalid("Commit on a cache that was never created");
  if (reservation.consumed()) {
    return Status::Make(StatusCode::kInternal, "reservation already consumed");
  }
  if (reservation.transaction_id_ == 0) {
    return Status::Make(StatusCode::kInternal, "empty reservation cannot be committed");
  }
  const auto it = pending_.find(reservation.transaction_id_);
  if (it == pending_.end()) {
    return Status::Make(StatusCode::kInternal,
                        "unknown transaction " + std::to_string(reservation.transaction_id_));
  }
  if (it->second.id != reservation.id_ || it->second.blocks != reservation.blocks_) {
    return Status::Make(StatusCode::kInternal, "stale reservation: transaction content mismatch");
  }
  SequenceKvState& state = states_[reservation.id_];
  state.id = reservation.id_;
  state.blocks.insert(state.blocks.end(), reservation.blocks_.begin(), reservation.blocks_.end());
  reserved_blocks_ -= reservation.blocks_.size();
  pending_.erase(it);
  pending_sequences_.erase(reservation.id_);
  reservation.consumed_ = true;
  reservation.blocks_.clear();
  update_high_water();
  return Status::Ok();
}

Status PagedKvCache::Rollback(KvReservation&& reservation) {
  if (!created_) return invalid("Rollback on a cache that was never created");
  if (reservation.consumed()) {
    return Status::Make(StatusCode::kInternal, "reservation already consumed");
  }
  if (reservation.transaction_id_ == 0) {
    return Status::Make(StatusCode::kInternal, "empty reservation cannot be rolled back");
  }
  const auto it = pending_.find(reservation.transaction_id_);
  if (it == pending_.end()) {
    return Status::Make(StatusCode::kInternal,
                        "unknown transaction " + std::to_string(reservation.transaction_id_));
  }
  if (it->second.id != reservation.id_ || it->second.blocks != reservation.blocks_) {
    return Status::Make(StatusCode::kInternal, "stale reservation: transaction content mismatch");
  }
  return_blocks(reservation.blocks_);
  reserved_blocks_ -= reservation.blocks_.size();
  pending_.erase(it);
  pending_sequences_.erase(reservation.id_);
  reservation.consumed_ = true;
  reservation.blocks_.clear();
  return Status::Ok();
}

Status PagedKvCache::ReserveBatch(const std::vector<SequenceReservationRequest>& requests,
                                  KvReservationBatch* out) {
  if (!created_) return invalid("ReserveBatch on a cache that was never created");
  if (out == nullptr) return invalid("ReserveBatch needs an output batch");
  out->reservations_.clear();
  if (requests.empty()) return Status::Ok();

  // ---- pass 1: validate everything, compute the total demand ----------------
  std::unordered_set<SequenceId> seen;
  int64_t total_needed = 0;
  std::vector<int64_t> needed(requests.size(), 0);
  for (size_t i = 0; i < requests.size(); ++i) {
    const SequenceId id = requests[i].id;
    if (id == kInvalidSequenceId) return invalid("ReserveBatch contains sequence id 0");
    if (!seen.insert(id).second) {
      return invalid("ReserveBatch contains duplicate sequence id " + std::to_string(id));
    }
    if (pending_sequences_.count(id) != 0) {
      return invalid("sequence " + std::to_string(id) + " already has a pending reservation");
    }
    Status err = Status::Ok();
    const int64_t n = needed_blocks_for(id, requests[i].additional_tokens, &err);
    if (n < 0) return err;
    needed[i] = n;
    total_needed += n;
  }
  if (total_needed > static_cast<int64_t>(free_list_.size())) {
    return Status::Make(StatusCode::kResourceExhausted,
                        "batch reserve needs " + std::to_string(total_needed) + " blocks but " +
                            std::to_string(free_list_.size()) + " are free");
  }

  // ---- pass 2: acquire (all-or-nothing) ------------------------------------
  for (size_t i = 0; i < requests.size(); ++i) {
    KvReservation r;
    r.id_ = requests[i].id;
    r.blocks_.reserve(static_cast<size_t>(needed[i]));
    for (int64_t k = 0; k < needed[i]; ++k) {
      if (free_list_.empty()) {  // defensive: pass 1 already proved capacity
        for (KvReservation& prev : out->reservations_) {
          return_blocks(prev.blocks_);
          pending_.erase(prev.transaction_id_);
          pending_sequences_.erase(prev.id_);
        }
        out->reservations_.clear();
        return Status::Make(StatusCode::kResourceExhausted, "free list emptied mid-batch");
      }
      const int32_t index = free_list_.back();
      free_list_.pop_back();
      r.blocks_.push_back(BlockHandle{index, generations_[static_cast<size_t>(index)]});
    }
    r.transaction_id_ = next_transaction_id_++;
    pending_.emplace(r.transaction_id_, Pending{r.id_, r.blocks_});
    pending_sequences_.insert(r.id_);
    reserved_blocks_ += r.blocks_.size();
    r.consumed_ = false;
    out->reservations_.push_back(std::move(r));
  }
  return Status::Ok();
}

Status PagedKvCache::CommitBatch(KvReservationBatch&& batch) {
  if (!created_) return invalid("CommitBatch on a cache that was never created");
  // ---- pass 1: validate every reservation before mutating anything ---------
  std::unordered_set<SequenceId> ids;
  for (const KvReservation& r : batch.reservations_) {
    if (r.consumed()) return Status::Make(StatusCode::kInternal, "reservation already consumed");
    const auto it = pending_.find(r.transaction_id_);
    if (it == pending_.end()) {
      return Status::Make(StatusCode::kInternal,
                          "unknown transaction " + std::to_string(r.transaction_id_));
    }
    if (it->second.id != r.id_ || it->second.blocks != r.blocks_) {
      return Status::Make(StatusCode::kInternal, "stale reservation in CommitBatch");
    }
    if (!ids.insert(r.id_).second) {
      return Status::Make(StatusCode::kInternal,
                          "duplicate sequence id in CommitBatch: " + std::to_string(r.id_));
    }
  }
  // ---- pass 2: publish all rows simultaneously ------------------------------
  for (KvReservation& r : batch.reservations_) {
    SequenceKvState& state = states_[r.id_];
    state.id = r.id_;
    state.blocks.insert(state.blocks.end(), r.blocks_.begin(), r.blocks_.end());
    reserved_blocks_ -= r.blocks_.size();
    pending_.erase(r.transaction_id_);
    pending_sequences_.erase(r.id_);
    r.consumed_ = true;
    r.blocks_.clear();
  }
  update_high_water();
  return Status::Ok();
}

Status PagedKvCache::RollbackBatch(KvReservationBatch&& batch) {
  if (!created_) return invalid("RollbackBatch on a cache that was never created");
  for (KvReservation& r : batch.reservations_) {
    if (r.consumed()) continue;  // already committed or rolled back: never touch twice
    const auto it = pending_.find(r.transaction_id_);
    if (it == pending_.end()) continue;
    return_blocks(r.blocks_);
    reserved_blocks_ -= r.blocks_.size();
    pending_.erase(it);
    pending_sequences_.erase(r.id_);
    r.consumed_ = true;
    r.blocks_.clear();
  }
  return Status::Ok();
}

Status PagedKvCache::Advance(SequenceId id, int64_t tokens) {
  std::vector<SequenceAdvance> batch{{id, tokens}};
  return AdvanceBatch(batch);
}

Status PagedKvCache::AdvanceBatch(const std::vector<SequenceAdvance>& advances) {
  if (!created_) return invalid("AdvanceBatch on a cache that was never created");
  if (advances.empty()) return invalid("AdvanceBatch with an empty vector");
  // ---- pass 1: validate the whole batch ------------------------------------
  std::unordered_set<SequenceId> seen;
  for (const SequenceAdvance& a : advances) {
    if (a.id == kInvalidSequenceId) return invalid("AdvanceBatch contains sequence id 0");
    if (!seen.insert(a.id).second) {
      return invalid("AdvanceBatch contains duplicate id " + std::to_string(a.id));
    }
    if (a.tokens <= 0) {
      return invalid("AdvanceBatch tokens must be > 0 for sequence " + std::to_string(a.id));
    }
    const auto it = states_.find(a.id);
    if (it == states_.end()) {
      return invalid("AdvanceBatch for unknown sequence " + std::to_string(a.id));
    }
    const int64_t capacity = it->second.reserved_tokens(config_.block_size_tokens);
    int64_t next = 0;
    if (!cadd(it->second.committed_tokens, a.tokens, &next)) {
      return Status::Make(StatusCode::kOutOfRange, "committed length overflow");
    }
    if (next > capacity) {
      return invalid("sequence " + std::to_string(a.id) + " would advance to " +
                     std::to_string(next) + " tokens beyond its reserved capacity " +
                     std::to_string(capacity));
    }
  }
  // ---- pass 2: update -------------------------------------------------------
  for (const SequenceAdvance& a : advances) {
    states_[a.id].committed_tokens += a.tokens;
  }
  return Status::Ok();
}

Status PagedKvCache::ViewSequence(SequenceId id, SequenceKvView* out) const {
  if (!created_) return invalid("ViewSequence on a cache that was never created");
  if (out == nullptr) return invalid("ViewSequence needs an output view");
  const auto it = states_.find(id);
  if (it == states_.end()) {
    return invalid("ViewSequence for unknown sequence " + std::to_string(id));
  }
  out->id = id;
  out->blocks = it->second.blocks;
  out->committed_tokens = it->second.committed_tokens;
  return Status::Ok();
}

Status PagedKvCache::CommittedTokens(SequenceId id, int64_t* out) const {
  if (!created_) return invalid("CommittedTokens on a cache that was never created");
  if (out == nullptr) return invalid("CommittedTokens needs an output");
  const auto it = states_.find(id);
  if (it == states_.end()) {
    return invalid("CommittedTokens for unknown sequence " + std::to_string(id));
  }
  *out = it->second.committed_tokens;
  return Status::Ok();
}

bool PagedKvCache::Exists(SequenceId id) const { return states_.find(id) != states_.end(); }

Status PagedKvCache::NeededBlocks(SequenceId id, int64_t additional_tokens, int64_t* out) const {
  if (out == nullptr) return invalid("NeededBlocks needs an output");
  Status err = Status::Ok();
  const int64_t n = needed_blocks_for(id, additional_tokens, &err);
  if (n < 0) return err;
  *out = n;
  return Status::Ok();
}

Status PagedKvCache::ReleaseSequence(const SequenceKvView& view) {
  if (!created_) return invalid("ReleaseSequence on a cache that was never created");
  const auto it = states_.find(view.id);
  if (it == states_.end()) {
    return invalid("ReleaseSequence for unknown sequence " + std::to_string(view.id) +
                   " (already released?)");
  }
  const SequenceKvState& state = it->second;
  if (state.committed_tokens != view.committed_tokens) {
    return invalid("stale SequenceKvView for " + std::to_string(view.id) + ": committed " +
                   std::to_string(view.committed_tokens) + " != " +
                   std::to_string(state.committed_tokens));
  }
  if (state.blocks.size() != view.blocks.size()) {
    return invalid("stale SequenceKvView for " + std::to_string(view.id) + ": block count " +
                   std::to_string(view.blocks.size()) + " != " +
                   std::to_string(state.blocks.size()));
  }
  for (size_t i = 0; i < state.blocks.size(); ++i) {
    if (!(state.blocks[i] == view.blocks[i])) {
      return invalid("stale SequenceKvView for " + std::to_string(view.id) +
                     ": block/generation mismatch at index " + std::to_string(i));
    }
  }
  for (const BlockHandle& b : state.blocks) {
    generations_[static_cast<size_t>(b.index)] += 1;
  }
  return_blocks(state.blocks);
  states_.erase(it);
  ++release_count_;
  return Status::Ok();
}

Status PagedKvCache::ReleaseSequenceById(SequenceId id) {
  SequenceKvView view;
  Status st = ViewSequence(id, &view);
  if (!st.ok()) return st;
  return ReleaseSequence(view);
}

void PagedKvCache::ReleaseAll() {
  if (!created_) return;
  std::vector<SequenceId> ids;
  ids.reserve(states_.size());
  for (const auto& kv : states_) ids.push_back(kv.first);
  for (SequenceId id : ids) {
    SequenceKvView view;
    if (ViewSequence(id, &view).ok()) (void)ReleaseSequence(view);
  }
  for (auto& kv : pending_) {
    return_blocks(kv.second.blocks);
    reserved_blocks_ -= kv.second.blocks.size();
  }
  pending_.clear();
  pending_sequences_.clear();
}

Status PagedKvCache::CheckInvariants() const {
  if (!created_) return invalid("CheckInvariants on a cache that was never created");
  const size_t attached = attached_blocks();
  if (free_list_.size() + reserved_blocks_ + attached != total_blocks()) {
    return Status::Make(StatusCode::kInternal,
                        "block accounting broken: free=" + std::to_string(free_list_.size()) +
                            " reserved=" + std::to_string(reserved_blocks_) +
                            " attached=" + std::to_string(attached) +
                            " total=" + std::to_string(total_blocks()));
  }
  std::vector<uint8_t> seen(total_blocks(), 0);
  for (const int32_t idx : free_list_) {
    if (idx < 0 || static_cast<size_t>(idx) >= total_blocks()) {
      return Status::Make(StatusCode::kInternal, "free list holds an out-of-range block index");
    }
    if (seen[static_cast<size_t>(idx)] != 0) {
      return Status::Make(StatusCode::kInternal,
                          "block " + std::to_string(idx) + " appears twice in the accounting");
    }
    seen[static_cast<size_t>(idx)] = 1;
  }
  for (const auto& kv : pending_) {
    for (const BlockHandle& b : kv.second.blocks) {
      if (b.index < 0 || static_cast<size_t>(b.index) >= total_blocks()) {
        return Status::Make(StatusCode::kInternal, "pending reservation holds a bad block index");
      }
      if (seen[static_cast<size_t>(b.index)] != 0) {
        return Status::Make(StatusCode::kInternal,
                            "block " + std::to_string(b.index) + " is double-owned");
      }
      seen[static_cast<size_t>(b.index)] = 1;
    }
  }
  for (const auto& kv : states_) {
    if (kv.first == kInvalidSequenceId) {
      return Status::Make(StatusCode::kInternal, "sequence id 0 is attached to blocks");
    }
    if (kv.second.committed_tokens > kv.second.reserved_tokens(config_.block_size_tokens)) {
      return Status::Make(StatusCode::kInternal,
                          "committed length exceeds reserved capacity for sequence " +
                              std::to_string(kv.first));
    }
    for (const BlockHandle& b : kv.second.blocks) {
      if (b.index < 0 || static_cast<size_t>(b.index) >= total_blocks()) {
        return Status::Make(StatusCode::kInternal, "attached block index out of range");
      }
      if (seen[static_cast<size_t>(b.index)] != 0) {
        return Status::Make(StatusCode::kInternal,
                            "block " + std::to_string(b.index) + " is owned by two sequences");
      }
      seen[static_cast<size_t>(b.index)] = 1;
      if (generations_[static_cast<size_t>(b.index)] != b.generation) {
        return Status::Make(StatusCode::kInternal,
                            "block " + std::to_string(b.index) + " generation mismatch");
      }
    }
  }
  for (const auto& kv : pending_) {
    if (states_.count(kv.second.id) != 0 && pending_sequences_.count(kv.second.id) == 0) {
      return Status::Make(StatusCode::kInternal, "pending bookkeeping lost a sequence id");
    }
  }
  return Status::Ok();
}

}  // namespace metainfer
