#include "metainfer/batch_assembler.hpp"

#include <acl/acl.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "metainfer/ascend_device.hpp"
#include "metainfer/ascend_ops.hpp"

namespace metainfer {

namespace {
constexpr float kMaskHidden = -1e30f;

Status invalid(const std::string& msg) {
  return Status::Make(StatusCode::kInvalidArgument, msg);
}
}  // namespace

Status BatchAssembler::Initialize(const PagedKvConfig& kv_config, const BatchLimits& limits) {
  if (ready_) return invalid("BatchAssembler::Initialize called twice");
  if (limits.max_rows <= 0 || limits.max_tokens <= 0 || limits.block_table_stride <= 0 ||
      limits.max_kv_len <= 0 || limits.max_prefill_rows <= 0 || limits.max_prefill_chunk <= 0) {
    return invalid("BatchLimits contains a non-positive bound");
  }
  const int64_t stride_blocks =
      (limits.max_kv_len + kv_config.block_size_tokens - 1) / kv_config.block_size_tokens;
  if (limits.block_table_stride < stride_blocks) {
    return invalid("block_table_stride cannot address a full context");
  }
  kv_config_ = kv_config;
  limits_ = limits;

  const size_t B = static_cast<size_t>(limits.max_rows);
  const size_t T = static_cast<size_t>(limits.max_tokens);
  const size_t S = static_cast<size_t>(limits.max_kv_len);
  const size_t ST = static_cast<size_t>(limits.block_table_stride);
  // decode: [group][rows][Nkv][S]; prefill: [rows][q_max][S]
  const size_t decode_mask_bytes =
      2 * B * static_cast<size_t>(kv_config.num_kv_heads) * S * 4;
  const size_t prefill_mask_bytes = static_cast<size_t>(limits.max_prefill_rows) *
                                    static_cast<size_t>(limits.max_prefill_chunk) * S * 4;
  const size_t mask_bytes = std::max(decode_mask_bytes, prefill_mask_bytes);
  // Iteration-13 A5 size guard: the host-expanded prefill mask may never exceed
  // this cap (default 8 MiB, env METAINFER_PREFILL_MASK_EXPAND_BYTES) NOR the
  // mask buffer that is actually allocated, so the expansion can never grow an
  // allocation and can never be attempted for a long-context chunked prefill
  // (rows=2, q=256, S=4096 would need 128 MiB of host fill + H2D PER TICK).
  {
    size_t cap = 8ull * 1024ull * 1024ull;
    const char* envcap = std::getenv("METAINFER_PREFILL_MASK_EXPAND_BYTES");
    if (envcap != nullptr) {
      const long long v = std::atoll(envcap);
      if (v > 0) cap = static_cast<size_t>(v);
    }
    mask_expand_cap_ = std::min(cap, mask_bytes);
  }
  // [rows, heads, S_max] int64 IndexSelect mapping (see SubBatch::gather_index).
  // Sized for the wider of the composed [rows, Nkv, S] layout and the
  // head-expanded route-C [rows, Nq, S] layout.
  const size_t gather_heads = std::max<size_t>(
      static_cast<size_t>(kv_config.num_kv_heads), static_cast<size_t>(limits.num_q_heads));
  const size_t gather_index_bytes = B * gather_heads * S * 8;
  // Iteration-13 A4: the merged K|V routes need the DOUBLED index arrays.  They
  // are allocated unconditionally (one allocation each, never per tick) so the
  // route can be switched at start-up without re-sizing anything; they are only
  // FILLED and UPLOADED when the merged route is actually served.
  const size_t gather_index2_bytes = 2 * gather_index_bytes;
  const size_t slot_rows2_bytes = 2 * T * 8;

  struct Spec {
    DeviceBuffer* buf;
    const char* what;
    size_t bytes;
  };
  const Spec specs[] = {
      {&ids_i64_, "assembler ids_i64", T * 8},
      {&positions_i64_, "assembler positions_i64", T * 8},
      {&slot_rows_i64_, "assembler slot_rows_i64", T * 8},
      {&slot_rows_i32_, "assembler slot_rows_i32", T * 4},
      {&block_tables_, "assembler block_tables", B * ST * 4},
      {&past_lengths_, "assembler past_lengths", B * 4},
      {&gather_index_[0], "assembler gather_index0", gather_index_bytes},
      {&gather_index_[1], "assembler gather_index1", gather_index_bytes},
      {&gather_index2_[0], "assembler gather_index2_0", gather_index2_bytes},
      {&gather_index2_[1], "assembler gather_index2_1", gather_index2_bytes},
      {&slot_rows2_[0], "assembler slot_rows2_0", slot_rows2_bytes},
      {&slot_rows2_[1], "assembler slot_rows2_1", slot_rows2_bytes},
      {&mask_[0], "assembler mask0", mask_bytes},
      {&mask_[1], "assembler mask1", mask_bytes},
      {&sample_index_[0], "assembler sample_index0", B * 8},
      {&sample_index_[1], "assembler sample_index1", B * 8},
  };
  for (const Spec& s : specs) {
    std::string err;
    if (!s.buf->allocate(s.bytes, s.what, &err)) {
      return Status::Make(StatusCode::kBackendError, err);
    }
  }
  stage_ids_.resize(T);
  stage_positions_.resize(T);
  stage_samples_.resize(B);
  stage_slot32_.resize(T);
  ready_ = true;
  return Status::Ok();
}

int64_t BatchAssembler::write_plane_rows() const {
  // Rows in ONE plane of ONE layer for the write view [pool_rows, Nkv*D].
  return static_cast<int64_t>(kv_config_.num_blocks) * kv_config_.block_size_tokens;
}
int64_t BatchAssembler::gather_plane_rows() const {
  // Rows in ONE plane of ONE layer for the gather view [pool_rows*Nkv, D].
  return write_plane_rows() * kv_config_.num_kv_heads;
}

Status BatchAssembler::Assemble(const StepPlan& plan, const PagedKvCache& kv,
                                PackedSequenceBatch* out) {
  if (!ready_) return invalid("BatchAssembler used before Initialize");
  if (out == nullptr) return invalid("Assemble needs an output batch");
  if (plan.rows.empty()) return invalid("Assemble on an empty StepPlan");

  const int64_t B = static_cast<int64_t>(plan.rows.size());
  if (B > limits_.max_rows) {
    return invalid("StepPlan has more rows than the assembler was sized for");
  }
  const int64_t bs = kv.block_size();

  // ---- row ranges: decode rows first, then prefill rows ---------------------
  int64_t decode_end = 0;
  while (decode_end < B && plan.rows[static_cast<size_t>(decode_end)].kind == StepKind::kDecode) {
    ++decode_end;
  }
  for (int64_t b = decode_end; b < B; ++b) {
    if (plan.rows[static_cast<size_t>(b)].kind != StepKind::kPrefill) {
      return invalid("StepPlan rows must group all decode rows before all prefill rows");
    }
  }

  int64_t T = 0;
  for (const ScheduledSequence& r : plan.rows) {
    if (r.q_len() <= 0) return invalid("scheduled row with zero tokens");
    if (r.input_token_ids.data == nullptr) return invalid("scheduled row without token storage");
    T += r.q_len();
  }
  if (T > limits_.max_tokens) {
    return invalid("StepPlan schedules " + std::to_string(T) + " tokens over the budget " +
                   std::to_string(limits_.max_tokens));
  }

  out->plan_id = plan.plan_id;
  out->kv_address_kind = KvAddressKind::kPagedBlocks;
  out->block_table_stride = static_cast<int32_t>(limits_.block_table_stride);
  out->max_total_tokens = limits_.max_tokens;
  out->vocab_size = limits_.vocab_size;
  // Iteration-9 W4: device greedy argmax applies to EVERY all-greedy tick,
  // INCLUDING mixed (prefill+decode) ticks.  The LM head already runs only on
  // the R gathered sample rows and a prefill row's last token is argmaxed
  // exactly like a decode row's, so the old `kind != kDecode` clause was
  // over-conservative: it forced every mixed tick to download R*V fp32 logits
  // (~9.7 MB at R=16) and run the host greedy_argmax_tie.  all_greedy now
  // requires temperature<=0 for EVERY row.  top_k/top_p/repetition_penalty are
  // INERT at temperature 0 in Sampler::sample_with_rng (it returns
  // greedy_argmax_tie immediately), so no non-greedy policy can be bypassed;
  // the defensive clauses below also clear all_greedy if any row carries an
  // active top_k/top_p/repetition_penalty, so the guard stays correct if the
  // sampler ever grows a temperature-0 penalty path (perf_plan.md hard rule).
  out->all_greedy = true;
  for (const ScheduledSequence& row : plan.rows) {
    const SamplingConfig& s = row.sampling;
    const bool top_k_active = (s.top_k > 0 && s.top_k < limits_.vocab_size);
    const bool top_p_active = (s.top_p > 0.0f && s.top_p < 1.0f);
    const bool rep_active = (s.repetition_penalty != 1.0f);
    if (s.temperature > 0.0f || top_k_active || top_p_active || rep_active) {
      out->all_greedy = false;
      break;
    }
  }

  out->sequence_ids.resize(static_cast<size_t>(B));
  out->past_lengths.resize(static_cast<size_t>(B));
  out->q_lens.resize(static_cast<size_t>(B));
  out->row_is_decode.resize(static_cast<size_t>(B));
  out->block_tables.resize(static_cast<size_t>(B) * static_cast<size_t>(limits_.block_table_stride));
  out->sequence_offsets.resize(static_cast<size_t>(B) + 1);
  out->token_ids.resize(static_cast<size_t>(T));
  out->positions.resize(static_cast<size_t>(T));
  out->token_rows.resize(static_cast<size_t>(T));
  out->slot_rows.resize(static_cast<size_t>(T));

  // ---- global packed arrays -------------------------------------------------
  int64_t token_cursor = 0;
  std::vector<SequenceKvView> views(static_cast<size_t>(B));
  for (int64_t b = 0; b < B; ++b) {
    const ScheduledSequence& r = plan.rows[static_cast<size_t>(b)];
    Status st = kv.ViewSequence(r.sequence_id, &views[static_cast<size_t>(b)]);
    if (!st.ok()) return st;
    const SequenceKvView& view = views[static_cast<size_t>(b)];
    if (view.committed_tokens != r.past_length) {
      return invalid("sequence " + std::to_string(r.sequence_id) + " committed " +
                     std::to_string(view.committed_tokens) + " but the plan says past_length " +
                     std::to_string(r.past_length));
    }
    const int64_t q = r.q_len();
    out->sequence_ids[static_cast<size_t>(b)] = r.sequence_id;
    out->past_lengths[static_cast<size_t>(b)] = static_cast<int32_t>(r.past_length);
    out->q_lens[static_cast<size_t>(b)] = static_cast<int32_t>(q);
    out->row_is_decode[static_cast<size_t>(b)] = (r.kind == StepKind::kDecode) ? 1 : 0;
    out->sequence_offsets[static_cast<size_t>(b)] = static_cast<int32_t>(token_cursor);

    const int64_t need = (r.past_length + q + bs - 1) / bs;
    if (need > limits_.block_table_stride) {
      return invalid("a row needs more blocks than the block table stride");
    }
    int32_t* table = out->block_tables.data() + b * limits_.block_table_stride;
    for (int64_t j = 0; j < limits_.block_table_stride; ++j) {
      table[j] = (j < need) ? view.blocks[static_cast<size_t>(j)].index : -1;
    }
    for (int64_t l = 0; l < q; ++l) {
      const int64_t t = token_cursor + l;
      const int64_t pos = r.past_length + l;
      out->token_ids[static_cast<size_t>(t)] = r.input_token_ids.data[l];
      out->positions[static_cast<size_t>(t)] = static_cast<int32_t>(pos);
      out->token_rows[static_cast<size_t>(t)] = static_cast<int32_t>(b);
      out->slot_rows[static_cast<size_t>(t)] =
          static_cast<int64_t>(view.blocks[static_cast<size_t>(pos / bs)].index) * bs + (pos % bs);
    }
    token_cursor += q;
  }
  out->sequence_offsets[static_cast<size_t>(B)] = static_cast<int32_t>(token_cursor);

  // ---- sub-batches ----------------------------------------------------------
  // Exactly two slots are kept alive so the (potentially multi-megabyte) gather
  // index and mask vectors are reused instead of reallocated every tick.  An
  // unused slot has row_begin == row_end.
  out->sub_batches.resize(kMaxSubBatches);
  const int64_t ranges[2][2] = {{0, decode_end}, {decode_end, B}};
  const StepKind kinds[2] = {StepKind::kDecode, StepKind::kPrefill};
  for (int64_t s = 0; s < 2; ++s) {
    const int64_t begin = ranges[s][0];
    const int64_t end = ranges[s][1];
    SubBatch& sb = out->sub_batches[static_cast<size_t>(s)];
    sb.gather_index.clear();
    sb.gather_index2.clear();
    sb.slot_rows2.clear();
    sb.mask.clear();
    sb.row_sample_slot.clear();
    sb.sample_token_index.clear();
    if (begin >= end) {
      sb.kind = kinds[s];
      sb.row_begin = static_cast<int32_t>(begin);
      sb.row_end = static_cast<int32_t>(begin);
      sb.token_begin = out->sequence_offsets[static_cast<size_t>(begin)];
      sb.token_end = sb.token_begin;
      sb.gather_blocks_per_row = 0;
      sb.kv_len_max = 0;
      sb.q_len_max = 0;
      sb.needs_mask = false;
      continue;
    }
    sb.kind = kinds[s];
    sb.row_begin = static_cast<int32_t>(begin);
    sb.row_end = static_cast<int32_t>(end);
    sb.token_begin = out->sequence_offsets[static_cast<size_t>(begin)];
    sb.token_end = out->sequence_offsets[static_cast<size_t>(end)];
    const int64_t sb_rows = end - begin;

    int64_t mb = 0, q_max = 0;
    for (int64_t b = begin; b < end; ++b) {
      const int64_t kv_len = out->past_lengths[static_cast<size_t>(b)] +
                             out->q_lens[static_cast<size_t>(b)];
      mb = std::max(mb, (kv_len + bs - 1) / bs);
      q_max = std::max<int64_t>(q_max, out->q_lens[static_cast<size_t>(b)]);
    }
    if (mb <= 0) return invalid("sub-batch needs no blocks");
    if (mb > limits_.block_table_stride) return invalid("sub-batch mb exceeds the stride");
    sb.gather_blocks_per_row = static_cast<int32_t>(mb);
    sb.kv_len_max = static_cast<int32_t>(mb * bs);
    sb.q_len_max = static_cast<int32_t>(q_max);
    if (sb.kv_len_max > limits_.max_kv_len) return invalid("sub-batch kv_len_max out of bounds");

    // [rows, heads, S_max] slot mapping.  The pool layer is viewed as
    // [num_blocks*block_size*Nkv, D]; element (r, n, s) therefore selects row
    // physical_slot(r,s)*Nkv + n, which lands the result in a contiguous
    // [rows, heads, S_max, D] buffer.  On the head-expanded route-C decode
    // layout (AscendOps::decode_attention_allheads()) every KV head is
    // repeated to its query heads (GQA h -> h/group) so the composed batched
    // matmul runs with batch = rows*Nq and no group loop.
    const int64_t nkv = kv_config_.num_kv_heads;
    const bool allheads = (sb.kind == StepKind::kDecode) && AscendOps::decode_attention_allheads();
    const int64_t gather_heads = allheads ? limits_.num_q_heads : nkv;
    const int64_t head_group = allheads ? (limits_.num_q_heads / nkv) : 1;
    sb.gather_index.resize(static_cast<size_t>(sb_rows * gather_heads * sb.kv_len_max));
    std::vector<int64_t> slot_of(static_cast<size_t>(sb.kv_len_max), 0);
    for (int64_t r = 0; r < sb_rows; ++r) {
      const int64_t b = begin + r;
      const SequenceKvView& view = views[static_cast<size_t>(b)];
      const int64_t nblocks = static_cast<int64_t>(view.blocks.size());
      for (int64_t s2 = 0; s2 < sb.kv_len_max; ++s2) {
        const int64_t block = s2 / bs;
        // Beyond a row's own reserved blocks the entry points at physical slot
        // 0, which is a real, finite slot; the additive mask hides the column.
        // Blocks beyond this row's reservation are masked out.  Point every
        // padding position at physical slot 0 (not block-0 + within) so the
        // gather index matches the validator and never reads a different
        // row's block when rows have different lengths.
        if (block < nblocks) {
          slot_of[static_cast<size_t>(s2)] =
              static_cast<int64_t>(view.blocks[static_cast<size_t>(block)].index) * bs + (s2 % bs);
        } else {
          slot_of[static_cast<size_t>(s2)] = 0;
        }
      }
      for (int64_t n = 0; n < gather_heads; ++n) {
        const int64_t kv_head = allheads ? (n / head_group) : n;
        int64_t* dst = sb.gather_index.data() + static_cast<size_t>(r * gather_heads + n) *
                                                static_cast<size_t>(sb.kv_len_max);
        for (int64_t s2 = 0; s2 < sb.kv_len_max; ++s2) {
          dst[s2] = slot_of[static_cast<size_t>(s2)] * nkv + kv_head;
        }
      }
    }

    sb.needs_mask = false;
    if (sb.kind == StepKind::kDecode) {
      if (allheads) {
        // Route C: [rows*Nq, S] — one identical visible-length pattern per
        // (row, query head), consumed as a single same-shape add.
        sb.mask.assign(static_cast<size_t>(sb_rows * gather_heads * sb.kv_len_max), 0.0f);
        for (int64_t r = 0; r < sb_rows; ++r) {
          const int64_t b = begin + r;
          const int64_t visible = out->past_lengths[static_cast<size_t>(b)] + 1;
          if (visible != sb.kv_len_max) sb.needs_mask = true;
          for (int64_t hh = 0; hh < gather_heads; ++hh) {
            float* dst = sb.mask.data() + static_cast<size_t>((r * gather_heads + hh) *
                                                              sb.kv_len_max);
            for (int64_t s2 = 0; s2 < sb.kv_len_max; ++s2) {
              dst[s2] = (s2 < visible) ? 0.0f : kMaskHidden;
            }
          }
        }
      } else {
        // One row pattern per sequence, memcpy-expanded over group x Nkv heads so
        // the device add is a single same-shape op with no broadcasting.  The
        // fill order MUST match the scores layout of the selected composed
        // attention (iteration-10 W1): the collapsed group layout consumes
        // [row][n][g][S], the incumbent per-group loop [g][row][n][S].  The
        // content is group-invariant, so only the order differs.
        const bool collapse = AscendOps::decode_group_collapse_enabled();
        sb.mask.assign(static_cast<size_t>(2 * sb_rows * nkv * sb.kv_len_max), 0.0f);
        std::vector<float> base(static_cast<size_t>(sb_rows * sb.kv_len_max), 0.0f);
        for (int64_t r = 0; r < sb_rows; ++r) {
          const int64_t b = begin + r;
          const int64_t visible = out->past_lengths[static_cast<size_t>(b)] + 1;
          if (visible != sb.kv_len_max) sb.needs_mask = true;
          float* m = base.data() + r * sb.kv_len_max;
          for (int64_t s2 = 0; s2 < sb.kv_len_max; ++s2) {
            m[s2] = (s2 < visible) ? 0.0f : kMaskHidden;
          }
        }
        for (int64_t g = 0; g < 2; ++g) {
          for (int64_t r = 0; r < sb_rows; ++r) {
            for (int64_t n = 0; n < nkv; ++n) {
              const int64_t slice = collapse ? ((r * nkv + n) * 2 + g)
                                             : ((g * sb_rows + r) * nkv + n);
              float* dst = sb.mask.data() + slice * sb.kv_len_max;
              std::memcpy(dst, base.data() + r * sb.kv_len_max,
                          static_cast<size_t>(sb.kv_len_max) * sizeof(float));
            }
          }
        }
      }
    } else {
      // Iteration-13 A5: build each row's [q_len_max, kv_len_max] causal pattern
      // ONCE and memcpy-replicate it over the Nq query heads, so the device
      // issues ONE same-shape add per row per layer instead of Nq.  The pattern
      // is head-invariant, so the replicated bytes are bit-identical to what the
      // per-head path reads; only the number of launches changes.  Taken only
      // when the expanded mask fits the mandatory cap.
      // The expanded layout is RAGGED per row on purpose: the device add reads
      // rows h*q_b + t for THIS row's own q_b (attention_paged_prefill_row is
      // called per row with that row's q_len), so head h's block must be
      // [q_b, kv_len_max], not [q_len_max, kv_len_max].  Padding a short row up
      // to q_len_max would misalign every head after the first -- the numeric
      // oracle's ragged fixture is what caught that.
      const int64_t nq = limits_.num_q_heads;
      const size_t per_row =
          static_cast<size_t>(sb.q_len_max) * static_cast<size_t>(sb.kv_len_max);
      int64_t prefill_tokens = 0;
      for (int64_t r = 0; r < sb_rows; ++r) {
        prefill_tokens += out->q_lens[static_cast<size_t>(begin + r)];
      }
      const size_t expanded_total =
          static_cast<size_t>(nq) * static_cast<size_t>(sb.kv_len_max) *
          static_cast<size_t>(prefill_tokens);
      sb.mask_head_expanded = AscendOps::prefill_mask_expand_enabled() && nq > 1 &&
                              expanded_total * 4 <= mask_expand_cap_;
      sb.mask.resize(sb.mask_head_expanded ? expanded_total
                                           : static_cast<size_t>(sb_rows) * per_row);
      sb.needs_mask = true;  // prefill is always causal
      size_t cursor = 0;
      for (int64_t r = 0; r < sb_rows; ++r) {
        const int64_t b = begin + r;
        const int64_t past = out->past_lengths[static_cast<size_t>(b)];
        const int64_t q = out->q_lens[static_cast<size_t>(b)];
        float* m = sb.mask.data() + cursor;
        const int64_t rows_l = sb.mask_head_expanded ? q : sb.q_len_max;
        for (int64_t l = 0; l < rows_l; ++l) {
          const int64_t visible = (l < q) ? (past + l + 1) : 0;
          float* row = m + l * sb.kv_len_max;
          for (int64_t s2 = 0; s2 < sb.kv_len_max; ++s2) {
            row[s2] = (s2 < visible) ? 0.0f : kMaskHidden;
          }
        }
        const size_t one_head = static_cast<size_t>(q) * static_cast<size_t>(sb.kv_len_max);
        for (int64_t h = 1; sb.mask_head_expanded && h < nq; ++h) {
          std::memcpy(m + static_cast<size_t>(h) * one_head, m, one_head * sizeof(float));
        }
        cursor += sb.mask_head_expanded ? static_cast<size_t>(nq) * one_head
                                        : static_cast<size_t>(sb.q_len_max) *
                                              static_cast<size_t>(sb.kv_len_max);
      }
    }

    // Iteration-13 A4: the doubled index arrays for the merged K|V scatter and
    // gather.  Built only for the direction that is actually served, so an
    // A/B with one merge off pays no host or H2D cost for it.  Pure index
    // arithmetic on the already-validated single-plane entries: entry i keeps
    // its K-plane row and entry n+i is the same row offset by one plane, which
    // is exactly where V(i) lives in the layer-interleaved pool.
    if (AscendOps::paged_kv_gather_merged()) {
      const int64_t gp = gather_plane_rows();
      const size_t n = sb.gather_index.size();
      sb.gather_index2.resize(2 * n);
      for (size_t i = 0; i < n; ++i) {
        sb.gather_index2[i] = sb.gather_index[i];
        sb.gather_index2[n + i] = sb.gather_index[i] + gp;
      }
    }
    if (AscendOps::paged_kv_write_merged()) {
      const int64_t wp = write_plane_rows();
      const int64_t nt = sb.tokens();
      sb.slot_rows2.resize(static_cast<size_t>(2 * nt));
      for (int64_t t = 0; t < nt; ++t) {
        const int64_t srow = out->slot_rows[static_cast<size_t>(sb.token_begin + t)];
        sb.slot_rows2[static_cast<size_t>(t)] = srow;
        sb.slot_rows2[static_cast<size_t>(nt + t)] = srow + wp;
      }
    }

    int64_t slot = 0;
    sb.row_sample_slot.resize(static_cast<size_t>(sb_rows), -1);
    for (int64_t r = 0; r < sb_rows; ++r) {
      const int64_t b = begin + r;
      sb.row_sample_slot[static_cast<size_t>(r)] = -1;
      if (plan.rows[static_cast<size_t>(b)].samples_token) {
        sb.row_sample_slot[static_cast<size_t>(r)] = static_cast<int32_t>(slot);
        sb.sample_token_index.push_back(
            static_cast<int32_t>(out->sequence_offsets[static_cast<size_t>(b) + 1] - 1 -
                                 sb.token_begin));
        ++slot;
      }
    }
  }
  return Status::Ok();
}

Status BatchAssembler::Validate(const PackedSequenceBatch& batch, const PagedKvCache& kv) const {
  if (!ready_) return invalid("BatchAssembler used before Initialize");
  return batch.Validate(kv);
}

Status BatchAssembler::Upload(const PackedSequenceBatch& batch) {
  if (!ready_) return invalid("BatchAssembler used before Initialize");
  const int64_t B = batch.rows();
  const int64_t T = batch.tokens();
  if (B <= 0 || T <= 0) return invalid("Upload on an empty batch");
  std::string err;

  // Widen into the reusable HOST staging buffers (never into device pointers)
  // and mirror the int64 slot rows into the int32 width the PA-family ops take.
  for (int64_t t = 0; t < T; ++t) {
    stage_ids_[static_cast<size_t>(t)] = batch.token_ids[static_cast<size_t>(t)];
    stage_positions_[static_cast<size_t>(t)] = batch.positions[static_cast<size_t>(t)];
    stage_slot32_[static_cast<size_t>(t)] =
        static_cast<int32_t>(batch.slot_rows[static_cast<size_t>(t)]);
  }

  if (!ids_i64_.upload_async(stage_ids_.data(), static_cast<size_t>(T) * 8, &err) ||
      !positions_i64_.upload_async(stage_positions_.data(), static_cast<size_t>(T) * 8, &err) ||
      !slot_rows_i64_.upload_async(batch.slot_rows.data(), static_cast<size_t>(T) * 8, &err) ||
      !slot_rows_i32_.upload_async(stage_slot32_.data(), static_cast<size_t>(T) * 4, &err) ||
      !block_tables_.upload_async(batch.block_tables.data(),
                                  static_cast<size_t>(B) *
                                      static_cast<size_t>(batch.block_table_stride) * 4,
                                  &err) ||
      !past_lengths_.upload_async(batch.past_lengths.data(), static_cast<size_t>(B) * 4, &err)) {
    return Status::Make(StatusCode::kBackendError, "batch metadata upload failed: " + err);
  }

  for (size_t s = 0; s < batch.sub_batches.size() && s < kMaxSubBatches; ++s) {
    const SubBatch& sb = batch.sub_batches[s];
    if (sb.rows() <= 0 || sb.tokens() <= 0) continue;
    for (size_t i = 0; i < sb.sample_token_index.size(); ++i) {
      stage_samples_[i] = static_cast<int64_t>(sb.sample_token_index[i]);
    }
    if (!gather_index_[s].upload_async(sb.gather_index.data(), sb.gather_index.size() * 8, &err) ||
        !mask_[s].upload_async(sb.mask.data(), sb.mask.size() * 4, &err)) {
      return Status::Make(StatusCode::kBackendError, "sub-batch metadata upload failed: " + err);
    }
    // Iteration-13 A4: the doubled index arrays are uploaded only when they were
    // built, so a non-merged tick issues exactly the same H2D set as before.
    if (!sb.gather_index2.empty() &&
        !gather_index2_[s].upload_async(sb.gather_index2.data(), sb.gather_index2.size() * 8,
                                        &err)) {
      return Status::Make(StatusCode::kBackendError, "merged gather index upload failed: " + err);
    }
    if (!sb.slot_rows2.empty() &&
        !slot_rows2_[s].upload_async(sb.slot_rows2.data(), sb.slot_rows2.size() * 8, &err)) {
      return Status::Make(StatusCode::kBackendError, "merged slot index upload failed: " + err);
    }
    if (!sb.sample_token_index.empty() &&
        !sample_index_[s].upload_async(stage_samples_.data(),
                                       sb.sample_token_index.size() * 8, &err)) {
      return Status::Make(StatusCode::kBackendError, "sample index upload failed: " + err);
    }
  }
  ++upload_count_;
  return Status::Ok();
}

}  // namespace metainfer
