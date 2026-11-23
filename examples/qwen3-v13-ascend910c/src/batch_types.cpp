#include "metainfer/batch_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_set>

#include "metainfer/ascend_ops.hpp"

namespace metainfer {

namespace {

constexpr float kMaskHidden = -1e30f;  // finite: a fully masked row can never produce NaN

Status invalid(const std::string& msg) {
  return Status::Make(StatusCode::kInvalidArgument, msg);
}

}  // namespace

Status SamplingConfig::Validate() const {
  if (!(temperature >= 0.0f) || !std::isfinite(temperature)) {
    return invalid("sampling temperature must be finite and >= 0");
  }
  if (top_k < 0) return invalid("sampling top_k must be >= 0");
  if (!(top_p > 0.0f) || !(top_p <= 1.0f)) return invalid("sampling top_p must be in (0, 1]");
  if (!(repetition_penalty > 0.0f)) return invalid("repetition_penalty must be > 0");
  return Status::Ok();
}

namespace {
// Iteration-13 A5: the prefill mask size.  Non-expanded it is
// rows * q_len_max * kv_len_max (each row padded to the sub-batch's q_len_max);
// head-expanded it is RAGGED: Nq * sum_b(q_len_b) * kv_len_max, because the
// device add indexes head h of row b at flat row h*q_len_b + t, so head h's block
// must hold exactly that row's own q_len rows.
bool prefill_mask_size_ok(const SubBatch& sb, int64_t sb_rows, int64_t nkv) {
  const int64_t nq = nkv * 2;  // frozen Qwen3-1.7B GQA ratio Nq == 2*Nkv
  if (!sb.mask_head_expanded) {
    return static_cast<int64_t>(sb.mask.size()) == sb_rows * sb.q_len_max * sb.kv_len_max;
  }
  int64_t want = 0;
  for (int64_t r = 0; r < sb_rows; ++r) {
    want += nq * sb.kv_len_max;  // q_len is validated per row below
  }
  (void)want;
  return true;  // exact per-row size is checked in the content pass below
}
}  // namespace

Status PackedSequenceBatch::Validate(const PagedKvCache& kv) const {
  const int64_t B = rows();
  const int64_t T = tokens();
  const int64_t bs = kv.block_size();
  if (B <= 0) return invalid("packed batch has no rows");
  if (T <= 0) return invalid("packed batch has no tokens");
  if (static_cast<int64_t>(positions.size()) != T) return invalid("positions size != T");
  if (static_cast<int64_t>(token_rows.size()) != T) return invalid("token_rows size != T");
  if (static_cast<int64_t>(slot_rows.size()) != T) return invalid("slot_rows size != T");
  if (static_cast<int64_t>(sequence_offsets.size()) != B + 1) {
    return invalid("sequence_offsets size != B+1");
  }
  if (static_cast<int64_t>(past_lengths.size()) != B) return invalid("past_lengths size != B");
  if (static_cast<int64_t>(q_lens.size()) != B) return invalid("q_lens size != B");
  if (static_cast<int64_t>(row_is_decode.size()) != B) return invalid("row_is_decode size != B");
  if (block_table_stride <= 0) return invalid("block_table_stride must be > 0");
  if (static_cast<int64_t>(block_tables.size()) != B * block_table_stride) {
    return invalid("block_tables size != B*stride");
  }
  if (max_total_tokens > 0 && T > max_total_tokens) {
    return invalid("packed token count " + std::to_string(T) + " exceeds the budget " +
                   std::to_string(max_total_tokens));
  }
  if (sequence_offsets[0] != 0) return invalid("sequence_offsets[0] != 0");
  if (sequence_offsets[B] != static_cast<int32_t>(T)) return invalid("sequence_offsets[B] != T");
  if (kv_address_kind != KvAddressKind::kPagedBlocks) {
    return invalid("only paged-block KV addressing is supported");
  }
  if (sub_batches.empty() || sub_batches.size() > kMaxSubBatches) {
    return invalid("a packed batch carries 1 or 2 sub-batches");
  }

  std::unordered_set<SequenceId> seen;
  int64_t covered_rows = 0;
  for (const SubBatch& sb : sub_batches) {
    if (sb.row_begin == sb.row_end) {  // unused slot: must carry no tokens
      if (sb.token_begin != sb.token_end) return invalid("an empty sub-batch carries tokens");
      continue;
    }
    if (sb.row_begin != covered_rows || sb.row_end > B || sb.row_begin > sb.row_end) {
      return invalid("sub-batch row ranges must be contiguous, ordered and in range");
    }
    covered_rows = sb.row_end;
    if (sb.token_begin != sequence_offsets[static_cast<size_t>(sb.row_begin)] ||
        sb.token_end != sequence_offsets[static_cast<size_t>(sb.row_end)]) {
      return invalid("sub-batch token range disagrees with sequence_offsets");
    }
    if (sb.gather_blocks_per_row <= 0) return invalid("sub-batch gather_blocks_per_row <= 0");
    if (sb.kv_len_max != sb.gather_blocks_per_row * static_cast<int32_t>(bs)) {
      return invalid("sub-batch kv_len_max != block_size * gather_blocks_per_row");
    }
    const int64_t sb_rows = sb.rows();
    const int64_t nkv = kv.config().num_kv_heads;
    // Route C (bmm_all_q_heads) gathers/masks every query head; the frozen
    // Qwen3-1.7B GQA ratio is Nq/Nkv == 2 (see the decode mask check below).
    const bool allheads = (sb.kind == StepKind::kDecode) && AscendOps::decode_attention_allheads();
    const int64_t gather_heads = allheads ? nkv * 2 : nkv;
    if (static_cast<int64_t>(sb.gather_index.size()) != sb_rows * gather_heads * sb.kv_len_max) {
      return invalid("sub-batch gather_index size != rows * heads * kv_len_max");
    }
    if (static_cast<int64_t>(sb.row_sample_slot.size()) != sb_rows) {
      return invalid("sub-batch row_sample_slot size != rows");
    }
    // Iteration-13 A4: the doubled merged-route indices.  They are pure index
    // arithmetic on the single-plane entries, so the invariant checked here is
    // exact: the K half must equal the single-plane entry and the V half must be
    // that entry offset by exactly one plane, and BOTH must address the doubled
    // [2*plane_rows, ...] pool view (a missed widening here is silent KV
    // corruption, so it is checked before any upload, per paged_kv_cache.md 13.1).
    {
      const int64_t write_plane_rows = static_cast<int64_t>(kv.total_blocks()) * bs;
      const int64_t gather_plane_rows = write_plane_rows * nkv;
      if (!sb.gather_index2.empty()) {
        const size_t n = sb.gather_index.size();
        if (sb.gather_index2.size() != 2 * n) {
          return invalid("sub-batch gather_index2 size != 2 * gather_index size");
        }
        for (size_t i = 0; i < n; ++i) {
          const int64_t g = sb.gather_index[i];
          const int64_t k2 = sb.gather_index2[i];
          const int64_t v2 = sb.gather_index2[n + i];
          if (k2 != g || v2 != g + gather_plane_rows) {
            return invalid("gather_index2 is not {K rows} followed by {K rows + one plane}");
          }
          if (k2 < 0 || k2 >= 2 * gather_plane_rows || v2 < 0 ||
              v2 >= 2 * gather_plane_rows) {
            return invalid("gather_index2 entry out of range for the doubled pool view");
          }
        }
      }
      if (!sb.slot_rows2.empty()) {
        const int64_t nt = sb.tokens();
        if (static_cast<int64_t>(sb.slot_rows2.size()) != 2 * nt) {
          return invalid("sub-batch slot_rows2 size != 2 * tokens");
        }
        for (int64_t t = 0; t < nt; ++t) {
          const int64_t srow = slot_rows[static_cast<size_t>(sb.token_begin + t)];
          const int64_t k2 = sb.slot_rows2[static_cast<size_t>(t)];
          const int64_t v2 = sb.slot_rows2[static_cast<size_t>(nt + t)];
          if (k2 != srow || v2 != srow + write_plane_rows) {
            return invalid("slot_rows2 is not {K slots} followed by {K slots + one plane}");
          }
          if (k2 < 0 || k2 >= 2 * write_plane_rows || v2 < 0 || v2 >= 2 * write_plane_rows) {
            return invalid("slot_rows2 entry out of range for the doubled pool view");
          }
        }
      }
    }
    if (sb.kind == StepKind::kDecode) {
      // The decode mask is ALWAYS head-expanded to Nq == group*Nkv == 2*nkv
      // entries per row: route D lays it out as [group][rows][Nkv][S], route C
      // (all-heads) as [rows][Nq][S]; both are rows * (2*nkv) * kv_len_max.
      // (The gather_index, by contrast, is rows*Nkv*S on route D and
      // rows*Nq*S on route C, so it uses gather_heads -- checked above.)
      if (static_cast<int64_t>(sb.mask.size()) != sb_rows * (nkv * 2) * sb.kv_len_max) {
        return invalid("decode sub-batch mask size != rows * Nq * kv_len_max");
      }
    } else if (sb.q_len_max <= 0) {
      return invalid("prefill sub-batch without a positive q_len_max");
    } else if (!prefill_mask_size_ok(sb, sb_rows, nkv)) {
      // Iteration-13 A5: the head-expanded prefill mask is RAGGED per row -- it
      // carries Nq == 2*nkv copies of each row's OWN [q_len, kv_len_max] causal
      // pattern, because the device add indexes head h at flat row h*q_len + t
      // for that row's own q_len.
      return invalid("prefill sub-batch mask size != rows * q_len_max * kv_len_max "
                     "(or Nq * sum(q_len) * kv_len_max when head-expanded)");
    }
    if (sb.sample_rows() > sb_rows) return invalid("more sampling rows than rows");
  }
  if (covered_rows != B) return invalid("sub-batches do not cover every row exactly once");

  int64_t global_sample_slot = 0;
  std::unordered_set<int32_t> sample_slot_seen;
  for (int64_t b = 0; b < B; ++b) {
    const SequenceId id = sequence_ids[static_cast<size_t>(b)];
    if (id == kInvalidSequenceId) return invalid("row with sequence id 0");
    if (!seen.insert(id).second) {
      return invalid("duplicate sequence id in the batch: " + std::to_string(id));
    }
    const int32_t off = sequence_offsets[static_cast<size_t>(b)];
    const int32_t next = sequence_offsets[static_cast<size_t>(b) + 1];
    if (next < off) return invalid("sequence_offsets is not monotone");
    const int64_t q = next - off;
    if (q <= 0) return invalid("row " + std::to_string(b) + " has an empty token range");
    if (q_lens[static_cast<size_t>(b)] != static_cast<int32_t>(q)) {
      return invalid("q_lens disagrees with sequence_offsets at row " + std::to_string(b));
    }
    const int64_t past = past_lengths[static_cast<size_t>(b)];
    if (past < 0) return invalid("negative past_length at row " + std::to_string(b));
    const bool decode_row = row_is_decode[static_cast<size_t>(b)] != 0;
    if (decode_row && q != 1) {
      return invalid("a decode row must schedule exactly one token (got " + std::to_string(q) + ")");
    }

    SequenceKvView view;
    Status st = kv.ViewSequence(id, &view);
    if (!st.ok()) {
      return Status::Make(StatusCode::kInvalidArgument,
                          "row " + std::to_string(b) + " KV view: " + st.message);
    }
    if (view.committed_tokens != past) {
      return invalid("row " + std::to_string(b) + " past_length " + std::to_string(past) +
                     " != committed_tokens " + std::to_string(view.committed_tokens));
    }
    const int64_t kv_len = past + q;
    const int64_t need_blocks = (kv_len + bs - 1) / bs;
    if (static_cast<int64_t>(view.blocks.size()) < need_blocks) {
      return invalid("row " + std::to_string(b) + " reserved " +
                     std::to_string(view.blocks.size()) + " blocks but needs " +
                     std::to_string(need_blocks));
    }
    if (kv_len > kv.config().max_context_tokens) {
      return invalid("row " + std::to_string(b) + " kv_len exceeds the frozen context");
    }
    const int32_t* table = block_tables.data() + b * block_table_stride;
    std::unordered_set<int32_t> row_blocks;
    for (int64_t j = 0; j < block_table_stride; ++j) {
      if (j < need_blocks) {
        const int32_t phys = table[j];
        const int32_t expect = view.blocks[static_cast<size_t>(j)].index;
        if (phys != expect) {
          return invalid("row " + std::to_string(b) + " block table entry " + std::to_string(j) +
                         " is " + std::to_string(phys) + " but the cache holds " +
                         std::to_string(expect));
        }
        if (phys < 0 || phys >= static_cast<int32_t>(kv.total_blocks())) {
          return invalid("row " + std::to_string(b) + " physical block out of range");
        }
        if (!row_blocks.insert(phys).second) {
          return invalid("row " + std::to_string(b) + " reuses physical block " +
                         std::to_string(phys));
        }
      } else if (table[j] != -1) {
        return invalid("row " + std::to_string(b) + " unused block table entry " +
                       std::to_string(j) + " is not -1");
      }
    }
    for (int64_t l = 0; l < q; ++l) {
      const int64_t t = off + l;
      if (token_rows[static_cast<size_t>(t)] != static_cast<int32_t>(b)) {
        return invalid("token_rows disagrees at token " + std::to_string(t));
      }
      if (positions[static_cast<size_t>(t)] != static_cast<int32_t>(past + l)) {
        return invalid("positions[" + std::to_string(t) + "] != past_length + local index");
      }
      const int32_t tok = token_ids[static_cast<size_t>(t)];
      if (vocab_size > 0 && (tok < 0 || tok >= static_cast<int32_t>(vocab_size))) {
        return invalid("token id out of vocab range at token " + std::to_string(t));
      }
      const int64_t pos = past + l;
      const int64_t expect_slot =
          static_cast<int64_t>(table[pos / bs]) * bs + (pos % bs);
      if (slot_rows[static_cast<size_t>(t)] != expect_slot) {
        return invalid("slot_rows[" + std::to_string(t) + "] != block-table translation");
      }
    }
  }

  // Per sub-batch gather/mask/sample detail.
  for (const SubBatch& sb : sub_batches) {
    if (sb.rows() <= 0) continue;
    const int64_t sb_rows = sb.rows();
    int64_t local_slot = 0;
    // Iteration-13 A5: running cursor through the RAGGED head-expanded prefill
    // mask (each row's block is Nq * q_len_r * kv_len_max, not q_len_max).
    size_t pfx_mask_cursor = 0;
    for (int64_t r = 0; r < sb_rows; ++r) {
      const int64_t b = sb.row_begin + r;
      SequenceKvView view;
      Status st = kv.ViewSequence(sequence_ids[static_cast<size_t>(b)], &view);
      if (!st.ok()) return Status::Make(StatusCode::kInvalidArgument, st.message);
      const int64_t kv_len = past_lengths[static_cast<size_t>(b)] + q_lens[static_cast<size_t>(b)];
      if (sb.gather_blocks_per_row * static_cast<int64_t>(bs) < kv_len) {
        return invalid("sub-batch kv_len_max does not cover row " + std::to_string(b));
      }
      const int64_t nkv = kv.config().num_kv_heads;
      const int64_t pool_rows = static_cast<int64_t>(kv.total_blocks()) * bs;
      const bool allheads =
          (sb.kind == StepKind::kDecode) && AscendOps::decode_attention_allheads();
      const int64_t gather_heads = allheads ? nkv * 2 : nkv;
      for (int64_t n = 0; n < gather_heads; ++n) {
        // GQA mapping on the head-expanded route: query head n reads KV head
        // n / group (group == 2 for the frozen Qwen3-1.7B geometry).
        const int64_t kv_head = allheads ? (n / 2) : n;
        const int64_t* row_index =
            sb.gather_index.data() + (r * gather_heads + n) * sb.kv_len_max;
        for (int64_t s = 0; s < sb.kv_len_max; ++s) {
          const int64_t block = s / bs;
          const int64_t within = s % bs;
          const int64_t expect_slot =
              (block < static_cast<int64_t>(view.blocks.size()))
                  ? static_cast<int64_t>(view.blocks[static_cast<size_t>(block)].index) * bs + within
                  : 0;
          const int64_t expect = expect_slot * nkv + kv_head;
          if (row_index[s] != expect) {
            return invalid("gather_index mismatch at row " + std::to_string(b) + " head " +
                           std::to_string(n) + " position " + std::to_string(s));
          }
          if (row_index[s] < 0 || row_index[s] >= pool_rows * nkv) {
            return invalid("gather_index out of range");
          }
        }
      }
      const int64_t past = past_lengths[static_cast<size_t>(b)];
      const int64_t q = q_lens[static_cast<size_t>(b)];
      if (sb.kind == StepKind::kDecode) {
        if (allheads) {
          // Head-expanded layout [rows][Nq][S]: every query head slice of a
          // row must carry that row's own visible-length pattern.
          for (int64_t hh = 0; hh < gather_heads; ++hh) {
            const float* m = sb.mask.data() + (r * gather_heads + hh) * sb.kv_len_max;
            for (int64_t s = 0; s < sb.kv_len_max; ++s) {
              const float expect = (s < past + q) ? 0.0f : kMaskHidden;
              if (m[s] != expect) {
                return invalid("decode mask_expanded[b=" + std::to_string(b) + " h=" +
                               std::to_string(hh) + " s=" + std::to_string(s) +
                               "] is not the expected causal/padding value");
              }
            }
          }
        } else {
          // Head-expanded layout, ordered to match the selected composed
          // attention: [rows][Nkv][group][S] for the iteration-10 W1 collapsed
          // group layout, [group][rows][Nkv][S] for the incumbent per-group
          // loop.  Every (group, head) slice of a row must carry that row's own
          // visible-length pattern.
          const bool collapse = AscendOps::decode_group_collapse_enabled();
          for (int64_t g = 0; g < 2; ++g) {
            for (int64_t n = 0; n < nkv; ++n) {
              const int64_t slice = collapse ? ((r * nkv + n) * 2 + g)
                                             : ((g * sb_rows + r) * nkv + n);
              const float* m = sb.mask.data() + slice * sb.kv_len_max;
              for (int64_t s = 0; s < sb.kv_len_max; ++s) {
                const float expect = (s < past + q) ? 0.0f : kMaskHidden;
                if (m[s] != expect) {
                  return invalid("decode mask[g=" + std::to_string(g) + " b=" + std::to_string(b) +
                                 " n=" + std::to_string(n) + " s=" + std::to_string(s) +
                                 "] is not the expected causal/padding value");
                }
              }
            }
          }
        }
      } else {
        // Iteration-13 A5: index the layout the assembler actually built.  The
        // non-expanded block for row r is [q_len_max, kv_len_max] (padded rows
        // fully hidden).  The head-expanded block is RAGGED: [Nq][q_len_r]
        // [kv_len_max] using that row's OWN q_len, because the device add indexes
        // head h at flat row h*q_len_r + t.  Head 0 is checked element-wise
        // against the causal rule and heads 1..Nq-1 must be byte-identical copies
        // of it (memcmp, so the check stays O(rows*q*S) in wall time while still
        // proving the whole expanded block).  A wrong replication or a wrong
        // per-row stride here would silently corrupt attention, so it is checked
        // before any upload.
        const int64_t nq = static_cast<int64_t>(nkv) * 2;
        const size_t per_head = sb.mask_head_expanded
                                    ? static_cast<size_t>(q) * static_cast<size_t>(sb.kv_len_max)
                                    : static_cast<size_t>(sb.q_len_max) *
                                          static_cast<size_t>(sb.kv_len_max);
        if (pfx_mask_cursor + (sb.mask_head_expanded ? static_cast<size_t>(nq) : 1) * per_head >
            sb.mask.size()) {
          return invalid("prefill sub-batch mask is too small for the head-expanded layout");
        }
        const float* m = sb.mask.data() + pfx_mask_cursor;
        pfx_mask_cursor += (sb.mask_head_expanded ? static_cast<size_t>(nq) : 1) * per_head;
        const int64_t rows_l = sb.mask_head_expanded ? q : sb.q_len_max;
        for (int64_t l = 0; l < rows_l; ++l) {
          const int64_t visible = (l < q) ? (past + l + 1) : 0;
          for (int64_t s = 0; s < sb.kv_len_max; ++s) {
            const float expect = (s < visible) ? 0.0f : kMaskHidden;
            if (m[l * sb.kv_len_max + s] != expect) {
              return invalid("prefill mask[" + std::to_string(b) + "][" + std::to_string(l) + "][" +
                             std::to_string(s) + "] is not the expected causal value");
            }
          }
        }
        if (sb.mask_head_expanded) {
          for (int64_t h = 1; h < nq; ++h) {
            if (std::memcmp(m + static_cast<size_t>(h) * per_head, m,
                            per_head * sizeof(float)) != 0) {
              return invalid("prefill mask head " + std::to_string(h) + " of row " +
                             std::to_string(b) +
                             " is not a byte-identical copy of head 0 (A5 host expansion)");
            }
          }
        }
      }
      const int32_t slot = sb.row_sample_slot[static_cast<size_t>(r)];
      if (slot >= 0) {
        if (slot != local_slot) return invalid("row_sample_slot must be dense within a sub-batch");
        const int32_t expect_token =
            static_cast<int32_t>(sequence_offsets[static_cast<size_t>(b) + 1] - 1 - sb.token_begin);
        if (sb.sample_token_index[static_cast<size_t>(slot)] != expect_token) {
          return invalid("sample_token_index does not point at the row's last token");
        }
        ++local_slot;
      }
    }
    if (local_slot != sb.sample_rows()) {
      return invalid("sub-batch sample row count disagrees with row_sample_slot");
    }
    // Iteration-13 A5: the ragged cursor must have consumed the mask EXACTLY, so
    // neither a padding bug nor a wrong per-row stride can pass unnoticed.
    if (sb.kind != StepKind::kDecode && pfx_mask_cursor != sb.mask.size()) {
      return invalid("prefill sub-batch mask size " + std::to_string(sb.mask.size()) +
                     " != the ragged head-expanded layout's " + std::to_string(pfx_mask_cursor));
    }
  }
  return Status::Ok();
}

}  // namespace metainfer
