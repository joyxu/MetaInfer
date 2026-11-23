#include "metainfer/qwen3_runtime.hpp"

#include <algorithm>
#include <cmath>

#include "metainfer/status.hpp"

namespace metainfer {

Qwen3Runtime::Qwen3Runtime(Qwen3GgufModel& model, const RuntimeConfig& rcfg)
    : model_(model), rcfg_(rcfg) {
  cfg_ = &model_.config();
}

bool Qwen3Runtime::initialize(std::string* err) {
  if (state_.initialized) return set_error(err, "Qwen3Runtime::initialize called twice");
  if (!cfg_->validate(err)) return false;
  if (rcfg_.max_seq_len > cfg_->max_seq_len || rcfg_.max_seq_len <= 0) {
    return set_error(err, "runtime max_seq_len out of range");
  }
  if (rcfg_.max_prefill_tokens <= 0 || rcfg_.max_prefill_tokens > rcfg_.max_seq_len) {
    return set_error(err, "runtime max_prefill_tokens out of range");
  }

  // One full context for exactly one sequence: 4096/16 == 256 blocks.
  PagedKvConfig kcfg = PagedKvConfig::FromContract(*cfg_, rcfg_.max_seq_len, 16, 1,
                                                   KvCapacityPolicy::kFullContextPerRequest, 0);
  kv_ = std::make_unique<PagedKvCache>();
  Status st = kv_->Create(kcfg);
  if (!st.ok()) return set_error(err, "facade KV pool: " + st.to_string());
  KvReservation reservation;
  st = kv_->Reserve(kFacadeSequenceId, rcfg_.max_seq_len, &reservation);
  if (!st.ok()) return set_error(err, "facade KV reservation: " + st.to_string());
  st = kv_->Commit(std::move(reservation));
  if (!st.ok()) return set_error(err, "facade KV commit: " + st.to_string());

  BatchRuntimeConfig bcfg;
  bcfg.max_seq_len = rcfg_.max_seq_len;
  bcfg.max_rows = 1;
  bcfg.max_tokens_per_step = rcfg_.max_prefill_tokens;
  bcfg.block_table_stride = kcfg.blocks_per_full_context_request();
  bcfg.max_prefill_rows = 1;
  bcfg.max_prefill_chunk = rcfg_.max_prefill_tokens;
  bcfg.prefill_attn_batched = false;
  bcfg.enable_device_greedy = false;  // B=1 facade must expose full logits
  runtime_ = std::make_unique<Qwen3BatchRuntime>(model_, *kv_, bcfg);
  if (!runtime_->initialize(err)) return false;

  BatchLimits limits;
  limits.max_rows = 1;
  limits.max_tokens = rcfg_.max_prefill_tokens;
  limits.block_table_stride = bcfg.block_table_stride;
  limits.max_kv_len = rcfg_.max_seq_len;
  limits.max_prefill_rows = 1;
  limits.max_prefill_chunk = rcfg_.max_prefill_tokens;
  limits.vocab_size = cfg_->vocab_size;
  assembler_ = std::make_unique<BatchAssembler>();
  st = assembler_->Initialize(kcfg, limits);
  if (!st.ok()) return set_error(err, "facade assembler: " + st.to_string());

  h_logits_.assign(static_cast<size_t>(cfg_->vocab_size), 0.0f);
  state_.initialized = true;
  state_.valid = true;
  state_.current_pos = 0;
  state_.n_prompt = 0;
  state_.has_logits = false;
  return true;
}

void Qwen3Runtime::reset() {
  if (kv_ != nullptr && kv_->created()) {
    SequenceKvView view;
    if (kv_->ViewSequence(kFacadeSequenceId, &view).ok()) {
      // The stream is synchronised at the end of every forward, so releasing
      // here can never race with a kernel that still reads these blocks.
      std::string err;
      if (!AscendDevice::instance().synchronize(&err)) log_warn("facade reset sync: " + err);
      (void)kv_->ReleaseSequence(view);
    }
    KvReservation reservation;
    if (kv_->Reserve(kFacadeSequenceId, rcfg_.max_seq_len, &reservation).ok()) {
      (void)kv_->Commit(std::move(reservation));
    }
  }
  state_.current_pos = 0;
  state_.n_prompt = 0;
  state_.valid = state_.initialized;
  state_.has_logits = false;
}

bool Qwen3Runtime::run_step(const int32_t* host_ids, int32_t n_tokens, int32_t past,
                            bool produce_logits, std::string* err) {
  const int64_t T = n_tokens;
  if (T <= 0 || T > rcfg_.max_prefill_tokens) {
    return set_error(err, "forward chunk size out of range: T=" + std::to_string(T));
  }
  if (past < 0 || static_cast<int64_t>(past) + T > rcfg_.max_seq_len) {
    return set_error(err, "forward exceeds context: past=" + std::to_string(past) +
                              " T=" + std::to_string(T) +
                              " max_seq_len=" + std::to_string(rcfg_.max_seq_len));
  }
  for (int32_t i = 0; i < n_tokens; ++i) {
    if (host_ids[i] < 0 || host_ids[i] >= cfg_->vocab_size) {
      return set_error(err, "token id out of vocab range at index " + std::to_string(i));
    }
  }
  int64_t committed = 0;
  Status st = kv_->CommittedTokens(kFacadeSequenceId, &committed);
  if (!st.ok()) return set_error(err, "facade KV view: " + st.to_string());
  if (committed != past) {
    return set_error(err, "facade KV committed length " + std::to_string(committed) +
                              " disagrees with the requested past " + std::to_string(past));
  }

  plan_.rows.clear();
  plan_.plan_id = ++plan_id_;
  plan_.scheduled_tokens = T;
  plan_.decode_rows = (T == 1 && past > 0) ? 1 : 0;
  plan_.prefill_rows = 1 - plan_.decode_rows;
  ScheduledSequence row;
  row.sequence_id = kFacadeSequenceId;
  row.kind = (plan_.decode_rows == 1) ? StepKind::kDecode : StepKind::kPrefill;
  row.input_token_ids = TokenRange{host_ids, static_cast<size_t>(n_tokens)};
  row.start_position = past;
  row.past_length = past;
  row.samples_token = produce_logits;
  row.sequence_generation = 0;
  plan_.rows.push_back(row);

  st = assembler_->Assemble(plan_, *kv_, &batch_);
  if (!st.ok()) return set_error(err, "facade assemble: " + st.to_string());
  st = assembler_->Validate(batch_, *kv_);
  if (!st.ok()) return set_error(err, "facade batch validation: " + st.to_string());
  st = assembler_->Upload(batch_);
  if (!st.ok()) return set_error(err, "facade metadata upload: " + st.to_string());

  if (!runtime_->Forward(batch_, *assembler_, &result_, err)) return false;

  // ONE atomic logical advance, only after the stream sync inside Forward.
  std::vector<SequenceAdvance> advances{{kFacadeSequenceId, T}};
  st = kv_->AdvanceBatch(advances);
  if (!st.ok()) {
    state_.valid = false;
    return set_error(err, "facade KV advance: " + st.to_string());
  }
  state_.current_pos = past + n_tokens;

  if (produce_logits) {
    if (result_.logits.size() < static_cast<size_t>(cfg_->vocab_size)) {
      state_.valid = false;
      return set_error(err, "forward produced no logits row");
    }
    h_logits_.assign(result_.logits.begin(),
                     result_.logits.begin() + static_cast<size_t>(cfg_->vocab_size));
    state_.has_logits = true;
  } else {
    state_.has_logits = false;
  }
  return true;
}

bool Qwen3Runtime::prefill(const std::vector<int32_t>& token_ids, std::string* err) {
  if (!state_.initialized || !state_.valid) {
    return set_error(err, "prefill on an uninitialised/invalid runtime");
  }
  if (state_.current_pos != 0 || state_.n_prompt != 0) {
    return set_error(err, "prefill requires a reset runtime (current_pos=" +
                              std::to_string(state_.current_pos) + ")");
  }
  const int32_t P = static_cast<int32_t>(token_ids.size());
  if (P <= 0) return set_error(err, "prefill with an empty prompt");
  if (P > rcfg_.max_seq_len) {
    return set_error(err, "prompt length " + std::to_string(P) + " exceeds max_seq_len " +
                              std::to_string(rcfg_.max_seq_len) + " (prompts are never truncated)");
  }
  state_.has_logits = false;
  const int32_t chunk = rcfg_.max_prefill_tokens;
  int32_t start = 0;
  while (start < P) {
    const int32_t T = std::min(chunk, P - start);
    const bool is_last = (start + T == P);
    if (!run_step(token_ids.data() + start, T, start, is_last, err)) {
      state_.valid = false;
      state_.has_logits = false;
      return false;
    }
    start += T;
  }
  state_.n_prompt = P;
  state_.has_logits = true;
  return true;
}

bool Qwen3Runtime::decode(int32_t token_id, std::string* err) {
  if (!state_.initialized || !state_.valid) {
    return set_error(err, "decode on an uninitialised/invalid runtime");
  }
  if (!state_.has_logits || state_.current_pos <= 0) {
    return set_error(err, "decode requires a committed prefill (has_logits=" +
                              std::to_string(state_.has_logits) +
                              ", current_pos=" + std::to_string(state_.current_pos) + ")");
  }
  if (state_.current_pos + 1 > rcfg_.max_seq_len) {
    return set_error(err, "decode would exceed max_seq_len (context full)");
  }
  state_.has_logits = false;
  if (!run_step(&token_id, 1, state_.current_pos, true, err)) {
    state_.valid = false;
    state_.has_logits = false;
    return false;
  }
  state_.has_logits = true;
  return true;
}

bool Qwen3Runtime::copy_argmax_to_host(int32_t* out, std::string* err) {
  if (!state_.has_logits) return set_error(err, "copy_argmax_to_host requires committed logits");
  if (!greedy_mode_) return set_error(err, "copy_argmax_to_host called in non-greedy mode");
  const int32_t id = Sampler::greedy_argmax_tie(h_logits_.data(),
                                                static_cast<int64_t>(h_logits_.size()),
                                                Sampler::greedy_tie_epsilon());
  if (id < 0 || id >= cfg_->vocab_size) {
    return set_error(err, "greedy argmax returned out-of-range id " + std::to_string(id));
  }
  *out = id;
  return true;
}

bool Qwen3Runtime::copy_logits_to_host(std::vector<float>* out, std::string* err) {
  if (!state_.has_logits) return set_error(err, "runtime has no readable logits");
  *out = h_logits_;  // downloaded + finite-checked on the commit path
  return true;
}

}  // namespace metainfer
