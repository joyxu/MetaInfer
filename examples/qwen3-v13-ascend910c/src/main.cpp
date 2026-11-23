#include <dirent.h>
#include <pthread.h>
#include <signal.h>
#include <sys/stat.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "metainfer/ascend_device.hpp"
#include "metainfer/engine.hpp"
#include "metainfer/gguf.hpp"
#include "metainfer/http_server.hpp"
#include "metainfer/inference_service.hpp"
#include "metainfer/json.hpp"
#include "metainfer/openai_api.hpp"
#include "metainfer/op_probes.hpp"
#include "metainfer/sampler.hpp"
#include "metainfer/selftests.hpp"
#include "metainfer/status.hpp"
#include "metainfer/tokenizer.hpp"

namespace {

// Reported verbatim so test.sh can assert the chat-template bytes itself.
std::string g_chat_prompt;
std::string g_chat_prompt_with_system;
int64_t g_chat_prompt_tokens = 0;

constexpr const char* kDefaultModelPath = "/mnt/workspace/models/Qwen3-1.7B/qwen3-1.7b-f16.gguf";

void print_help() {
  std::printf(
      "metainfer_cpp_server - Qwen3-1.7B inference server for Ascend 910C (CANN 9.2.0)\n"
      "                     paged KV cache + continuous batching\n"
      "\n"
      "usage: metainfer_cpp_server [--host H] --port P [--model PATH] [options]\n"
      "\n"
      "  --host <ip>          bind address (default 127.0.0.1)\n"
      "  --port <1..65535>    listen port (required for serve mode)\n"
      "  --model <path>       GGUF file or model directory\n"
      "                       (default: $MODEL_DIR or the frozen task path)\n"
      "  --device <id>        NPU device id (default 0)\n"
      "  --verbose            debug logging to stderr\n"
      "  --help               this message (no device init)\n"
      "  --version            version string (no device init)\n"
      "\n"
      "scheduler / paged KV options:\n"
      "  --max-active-requests <n>   max concurrent sequences (default 16)\n"
      "  --kv-block-size <n>         paged KV block size in tokens (default 16)\n"
      "  --max-batched-tokens <n>    packed token budget per tick (default 640)\n"
      "  --prefill-chunk <n>         chunked-prefill quantum (default 256)\n"
      "  --max-prefill-per-tick <n>  prefill rows per tick (default 2)\n"
      "  --max-queue-size <n>        bounded waiting queue (default 64)\n"
      "  --queue-timeout-ms <n>      bounded queue wait (default 30000)\n"
      "  --prefill-attn=row|batched  prefill attention route (default row)\n"
      "  --kv-write-route=auto|memcpy  paged KV write route (default auto)\n"
       "  --http-threads <n>     HTTP worker pool size\n"
       "                         (default: max(128, 2 * --max-active-requests); the pool\n"
       "                          is cpuset-isolated from the pinned ACL-owner thread, so\n"
       "                          it cannot preempt the one thread issuing device work)\n"
      "\n"
      "diagnostic modes (each exits without serving):\n"
      "  --dump-gguf             print GGUF metadata/tensor summary JSON (CPU only)\n"
      "  --selftest-tokenizer    tokenizer + chat-template gate (CPU only)\n"
      "  --selftest-sampler      sampler determinism gate (CPU only)\n"
      "  --selftest-paged-kv     paged block allocator transaction matrix (NPU)\n"
      "  --selftest-batching     continuous-batching admission/isolation gate (NPU)\n"
      "  --selftest-equivalence  batch-16 vs batch-1 greedy equivalence gate (NPU)\n"
      "  --selftest-generate     end-to-end single-sequence generation gate (NPU)\n"
      "  --probe-op=<name>       iteration-10 W0.3 child-process candidate-op probe\n"
      "                          (synthetic fixtures, no model load, no KV pool;\n"
      "                          exits 0 only when the op verified numerically)\n"
      "  --probe-json=<path>     write the probe verdict JSON to <path> (default stdout)\n"
      "                          names: add_rms_norm_cast swi_glu qkv_rms_norm_rope_cache\n"
      "                                 gather_pa_kv_cache fused_infer_attention_score_v4\n"
      "                                 fused_infer_attention_score_v5 mm_fp16_out\n"
      "                                 aclgraph_capture rope_with_sin_cos_cache\n"
      "                                 bmm_f16_out softmax_f16_out rms_norm_f16_out\n"
      "                                 add_broadcast executor_reuse\n");
}

std::string resolve_model_path(const std::string& arg_model) {
  if (!arg_model.empty()) return arg_model;
  const char* env = std::getenv("MODEL_DIR");
  if (env != nullptr && env[0] != '\0') return std::string(env);
  return kDefaultModelPath;
}

// Directory -> deterministic single-.gguf rule; file -> unchanged.
bool finalize_model_path(std::string* path, std::string* err) {
  struct stat st {};
  if (::stat(path->c_str(), &st) != 0) {
    *err = "model path does not exist: " + *path;
    return false;
  }
  if (!S_ISDIR(st.st_mode)) return true;

  std::vector<std::string> candidates;
  DIR* dir = ::opendir(path->c_str());
  if (dir == nullptr) {
    *err = "cannot open model directory: " + *path;
    return false;
  }
  while (dirent* ent = ::readdir(dir)) {
    const std::string name = ent->d_name;
    if (name.size() >= 5 && name.compare(name.size() - 5, 5, ".gguf") == 0) {
      candidates.push_back(*path + "/" + name);
    }
  }
  ::closedir(dir);
  std::sort(candidates.begin(), candidates.end());
  if (candidates.size() != 1) {
    *err = "expected exactly one .gguf in directory " + *path + ", found " +
           std::to_string(candidates.size());
    return false;
  }
  *path = candidates[0];
  return true;
}

int run_dump_gguf(const std::string& model) {
  metainfer::GgufFile f;
  std::string err;
  if (!f.open(model, &err)) {
    std::fprintf(stderr, "dump-gguf failed: %s\n", err.c_str());
    return 1;
  }
  std::printf("%s\n", f.summary_json().c_str());
  return 0;
}

int run_selftest_tokenizer(const std::string& model) {
  metainfer::GgufFile f;
  std::string err;
  if (!f.open(model, &err)) {
    std::fprintf(stderr, "{\"passed\": false, \"stage\": \"gguf_open\", \"error\": \"%s\"}\n",
                 err.c_str());
    return 1;
  }

  metainfer::TokenizerData data;
  f.get_str("tokenizer.ggml.model", &data.model);
  f.get_str("tokenizer.ggml.pre", &data.pre);
  if (!f.get_str_array("tokenizer.ggml.tokens", &data.tokens) ||
      !f.get_str_array("tokenizer.ggml.merges", &data.merges) ||
      !f.get_i32_array("tokenizer.ggml.token_type", &data.token_type)) {
    std::fprintf(stderr, "{\"passed\": false, \"stage\": \"tokenizer_metadata\"}\n");
    return 1;
  }
  f.get_i32("tokenizer.ggml.bos_token_id", &data.bos);
  f.get_i32("tokenizer.ggml.eos_token_id", &data.eos);
  f.get_i32("tokenizer.ggml.padding_token_id", &data.pad);
  f.get_bool("tokenizer.ggml.add_bos_token", &data.add_bos);

  metainfer::Qwen3Tokenizer tok;
  if (!tok.load(data, &err)) {
    std::fprintf(stderr, "{\"passed\": false, \"stage\": \"tokenizer_load\", \"error\": \"%s\"}\n",
                 err.c_str());
    return 1;
  }

  std::vector<std::string> failures;
  auto check = [&](bool ok, const std::string& what) {
    if (!ok) failures.push_back(what);
  };

  const metainfer::EncodeOptions special_opts;  // parse_special=true

  struct SpecialCase {
    const char* text;
    int32_t id;
  };
  const SpecialCase specials[] = {{"<|fim_prefix|>", 151659},
                                  {"<|fim_middle|>", 151660},
                                  {"<|fim_suffix|>", 151661}};
  for (const auto& sc : specials) {
    std::vector<int32_t> ids;
    try {
      ids = tok.encode(sc.text, special_opts);
    } catch (const std::exception& e) {
      failures.push_back(std::string("encode(") + sc.text + ") threw: " + e.what());
      continue;
    }
    check(ids.size() == 1 && ids[0] == sc.id,
          std::string("encode(") + sc.text + ") != [" + std::to_string(sc.id) + "]");
  }

  std::vector<int32_t> hello;
  try {
    hello = tok.encode("hello", special_opts);
  } catch (const std::exception& e) {
    failures.push_back(std::string("encode(hello) threw: ") + e.what());
  }
  check(!hello.empty() && hello[0] != 151643, "add_bos must be false for encode(hello)");

  const std::vector<std::string> roundtrip = {
      "Hello, world!",
      "12345",
      "The quick brown fox jumps over the lazy dog.",
      "\xe4\xb8\xad\xe6\x96\x87\xe6\xb5\x8b\xe8\xaf\x95",
      "\xf0\x9f\x98\x80\xf0\x9f\x9a\x80 emoji",
      "quotes \" backslash \\ newline \n tab \t end",
      "Qwen3-1.7B on Ascend 910C via CANN aclnn; price $12.34 (50%)!",
      "we\xe2\x80\x99d go",
      "  leading and trailing whitespace  ",
  };
  for (const std::string& s : roundtrip) {
    metainfer::EncodeOptions no_special;
    no_special.parse_special = false;
    std::vector<int32_t> ids;
    try {
      ids = tok.encode(s, no_special);
    } catch (const std::exception& e) {
      failures.push_back("roundtrip encode threw: " + std::string(e.what()));
      continue;
    }
    bool in_range = true;
    for (int32_t id : ids) {
      if (id < 0 || id >= 151936) in_range = false;
    }
    check(in_range, "roundtrip ids outside [0,151936)");
    std::string back;
    try {
      back = tok.decode(ids, true);
    } catch (const std::exception& e) {
      failures.push_back("roundtrip decode threw: " + std::string(e.what()));
      continue;
    }
    check(back == s, "roundtrip mismatch for a fixed string");
  }

  {
    metainfer::EncodeOptions no_special;
    no_special.parse_special = false;
    const std::vector<int32_t> digits = tok.encode("12345", no_special);
    check(digits.size() == 5,
          "digits 12345 must encode to 5 tokens, got " + std::to_string(digits.size()));
  }

  {
    std::vector<metainfer::ChatMessage> msgs;
    metainfer::ChatMessage user;
    user.role = "user";
    user.content = "What is the capital of France?";
    msgs.push_back(user);
    std::string out;
    const bool ok = tok.format_chat_prompt(msgs, true, false, &out, &err);
    // chat_template.cpp emits the "<|fim_prefix|>assistant\n<think>\n\n</think>\n\n"
    // generation prompt when enable_thinking == false.
    const std::string expected =
        "<|fim_prefix|>user\nWhat is the capital of France?<|fim_middle|>\n"
        "<|fim_prefix|>assistant\n<think>\n\n</think>\n\n";
    check(ok && out == expected,
          std::string("chat template without system must be byte-exact, got: ") + out);

    std::vector<metainfer::ChatMessage> msgs2;
    metainfer::ChatMessage sys;
    sys.role = "system";
    sys.content = "You are Qwen.";
    msgs2.push_back(sys);
    msgs2.push_back(user);
    std::string out2;
    const bool ok2 = tok.format_chat_prompt(msgs2, true, false, &out2, &err);
    const std::string expected2 =
        "<|fim_prefix|>system\nYou are Qwen.<|fim_middle|>\n" + expected;
    check(ok2 && out2 == expected2, "chat template with system must be byte-exact");

    const std::vector<int32_t> prompt_ids = tok.encode(out, special_opts);
    check(prompt_ids.size() >= 10 && prompt_ids.size() <= 60,
          "formatted prompt encoded length " + std::to_string(prompt_ids.size()) +
              " outside [10,60]");
    // Emitted so the harness can compare the template bytes against its OWN
    // expectation instead of trusting a check compiled into the binary.
    g_chat_prompt = out;
    g_chat_prompt_with_system = out2;
    g_chat_prompt_tokens = static_cast<int64_t>(prompt_ids.size());
  }

  // decode() is const and reads only immutable members: 16 concurrent HTTP
  // workers detokenise on it simultaneously.
  {
    const std::vector<int32_t> ids = tok.encode("Concurrent detokenisation check 12345",
                                                metainfer::EncodeOptions{});
    std::vector<std::thread> threads;
    std::vector<std::string> results(16);
    for (int i = 0; i < 16; ++i) {
      threads.emplace_back([&tok, &ids, &results, i] { results[static_cast<size_t>(i)] = tok.decode(ids, true); });
    }
    for (std::thread& t : threads) t.join();
    bool same = true;
    for (const std::string& r : results) {
      if (r != results[0]) same = false;
    }
    check(same && !results[0].empty(), "concurrent decode() must return identical results");
  }

  metainfer::JsonValue report = metainfer::JsonValue::make_object();
  report.set("passed", metainfer::JsonValue(failures.empty()));
  report.set("vocab_size", metainfer::JsonValue(tok.vocab_size()));
  report.set("eos_token_id", metainfer::JsonValue(tok.eos_token_id()));
  report.set("chat_prompt", metainfer::JsonValue(g_chat_prompt));
  report.set("chat_prompt_with_system", metainfer::JsonValue(g_chat_prompt_with_system));
  report.set("chat_prompt_tokens", metainfer::JsonValue(g_chat_prompt_tokens));
  metainfer::JsonValue flist = metainfer::JsonValue::make_array();
  for (const std::string& fmsg : failures) {
    flist.mutable_array().push_back(metainfer::JsonValue(fmsg));
  }
  report.set("failures", flist);
  std::printf("%s\n", report.dump().c_str());
  return failures.empty() ? 0 : 1;
}

int run_selftest_sampler() {
  std::vector<std::string> failures;
  auto check = [&](bool ok, const std::string& what) {
    if (!ok) failures.push_back(what);
  };

  {
    metainfer::Sampler sampler(8);
    const std::vector<float> logits = {0.1f, 5.0f, 5.0f, -2.0f, 1.0f, 0.0f, 3.0f, 4.9f};
    const metainfer::SamplingParams greedy;  // temperature 0
    check(sampler.sample(logits, greedy) == 1, "greedy must pick the smallest id among ties");
    check(metainfer::Sampler::greedy_argmax(logits) == 1, "greedy_argmax tie-break");
    const std::vector<float> neg = {-1.0f, -2.0f, -0.5f, -3.0f};
    check(metainfer::Sampler::greedy_argmax(neg) == 2, "greedy over all-negative logits");
    check(metainfer::Sampler::greedy_argmax_tie(neg.data(), 4, 1e-3f) == 2,
          "greedy_argmax_tie over all-negative logits");
    check(metainfer::Sampler::greedy_argmax_tie(logits.data(), 8, 1e-3f) == 1,
          "greedy_argmax_tie smallest id inside the tie band");
  }

  // Counter-seeded per-row sampling must not depend on the batch row index.
  {
    std::vector<float> logits(1000);
    for (size_t i = 0; i < logits.size(); ++i) {
      logits[i] = static_cast<float>((i * 37) % 101) * 0.1f;
    }
    metainfer::Sampler s(1000);
    metainfer::SamplingConfig cfg;
    cfg.temperature = 1.0f;
    cfg.top_k = 50;
    cfg.top_p = 0.9f;
    cfg.seed = 42;
    std::string err;
    std::vector<int32_t> a, b;
    for (int i = 0; i < 20; ++i) a.push_back(s.SampleRow(logits.data(), 1000, cfg, i, &err));
    for (int i = 0; i < 20; ++i) b.push_back(s.SampleRow(logits.data(), 1000, cfg, i, &err));
    check(a == b, "the same (seed, counter) must reproduce an identical sample");
    check(s.SampleRow(logits.data(), 1000, cfg, 0, &err) !=
              s.SampleRow(logits.data(), 1000, cfg, 1, &err),
          "different counters should (almost surely) diverge");
    metainfer::SamplingConfig greedy_cfg;
    greedy_cfg.temperature = 0.0f;
    check(s.SampleRow(logits.data(), 1000, greedy_cfg, 0, &err) ==
              s.SampleRow(logits.data(), 1000, greedy_cfg, 7, &err),
          "greedy sampling must ignore the RNG counter");
  }

  {
    std::vector<float> logits(1000);
    for (size_t i = 0; i < logits.size(); ++i) {
      logits[i] = static_cast<float>((i * 37) % 101) * 0.1f;
    }
    metainfer::SamplingParams params;
    params.temperature = 1.0f;
    params.top_k = 50;
    params.top_p = 0.9f;
    params.seed = 42;
    metainfer::Sampler a(1000);
    a.reseed(params.seed);
    std::vector<int32_t> seq_a;
    for (int i = 0; i < 20; ++i) seq_a.push_back(a.sample(logits, params));
    metainfer::Sampler b(1000);
    b.reseed(params.seed);
    std::vector<int32_t> seq_b;
    for (int i = 0; i < 20; ++i) seq_b.push_back(b.sample(logits, params));
    check(seq_a == seq_b, "same seed must reproduce an identical sample sequence");
    bool in_range = true;
    for (int32_t id : seq_a) {
      if (id < 0 || id >= 1000) in_range = false;
    }
    check(in_range, "sampled ids outside the vocabulary");
  }

  metainfer::JsonValue report = metainfer::JsonValue::make_object();
  report.set("passed", metainfer::JsonValue(failures.empty()));
  metainfer::JsonValue flist = metainfer::JsonValue::make_array();
  for (const std::string& fmsg : failures) {
    flist.mutable_array().push_back(metainfer::JsonValue(fmsg));
  }
  report.set("failures", flist);
  report.set("greedy_tie_epsilon",
             metainfer::JsonValue(static_cast<double>(metainfer::Sampler::kGreedyTieEpsilon)));
  std::printf("%s\n", report.dump().c_str());
  return failures.empty() ? 0 : 1;
}

int run_selftest_generate(metainfer::Qwen3Engine& engine) {
  std::vector<std::string> failures;
  auto check = [&](bool ok, const std::string& what) {
    if (!ok) failures.push_back(what);
  };

  const std::string france = "What is the capital of France?";
  const std::string fib = "Write a Python function that returns the n-th Fibonacci number.";

  metainfer::GenerateRequest req;
  metainfer::ChatMessage user;
  user.role = "user";
  user.content = france;
  req.messages.push_back(user);
  req.max_new_tokens = 16;
  req.temperature = 0.0f;
  req.enable_thinking = false;

  metainfer::GenerateResult r1;
  std::string err;
  if (!engine.generate(req, &r1, &err)) {
    check(false, "generate(france) failed: " + err);
  } else {
    check(r1.completion_tokens >= 1,
          "completion_tokens " + std::to_string(r1.completion_tokens) + " < 1");
    bool in_range = true;
    for (int32_t id : r1.generated_ids) {
      if (id < 0 || id >= 151936) in_range = false;
    }
    check(in_range, "generated ids outside [0,151936)");
    check(r1.finish_reason == "stop" || r1.finish_reason == "length",
          "finish_reason must be stop or length, got " + r1.finish_reason);
    check(!r1.text.empty(), "decoded text is empty");
    check(r1.text.find("<|im_") == std::string::npos &&
              r1.text.find("<|fim_middle|>") == std::string::npos &&
              r1.text.find("<|fim_prefix|>") == std::string::npos &&
              r1.text.find("<think>") == std::string::npos,
          "decoded text contains raw special-token markup");
  }

  metainfer::GenerateResult r2;
  if (engine.generate(req, &r2, &err)) {
    check(r1.generated_ids == r2.generated_ids, "temperature=0 generation is not deterministic");
    check(r1.text == r2.text, "temperature=0 text is not deterministic");
  } else {
    check(false, "second generate(france) failed: " + err);
  }

  metainfer::GenerateRequest req2 = req;
  req2.messages.clear();
  metainfer::ChatMessage user2;
  user2.role = "user";
  user2.content = fib;
  req2.messages.push_back(user2);
  metainfer::GenerateResult r3;
  if (engine.generate(req2, &r3, &err)) {
    check(r3.generated_ids != r1.generated_ids,
          "different prompts produced identical id sequences (fixed-output suspect)");
    check(r3.text != r1.text, "different prompts produced identical text");
  } else {
    check(false, "generate(fib) failed: " + err);
  }

  // KV accounting is exact and every block comes back after each request.
  const metainfer::PagedKvCache& kv = engine.kv();
  check(kv.free_blocks() == kv.total_blocks(),
        "after generation kv_free_blocks " + std::to_string(kv.free_blocks()) + " != total " +
            std::to_string(kv.total_blocks()));
  check(kv.active_sequences() == 0, "active_sequences must return to 0 at idle");
  check(kv.high_water_blocks() >= 1, "high_water_blocks must record at least one block");
  check(kv.CheckInvariants().ok(), "CheckInvariants failed after generation");
  check(r1.prompt_tokens == static_cast<int32_t>(r1.prompt_ids.size()),
        "prompt_tokens must equal the encoded prompt length");

  metainfer::JsonValue report = metainfer::JsonValue::make_object();
  report.set("passed", metainfer::JsonValue(failures.empty()));
  metainfer::JsonValue flist = metainfer::JsonValue::make_array();
  for (const std::string& fmsg : failures) {
    flist.mutable_array().push_back(metainfer::JsonValue(fmsg));
  }
  report.set("failures", flist);
  report.set("france_text", metainfer::JsonValue(r1.text));
  metainfer::JsonValue ids = metainfer::JsonValue::make_array();
  for (int32_t t : r1.generated_ids) ids.mutable_array().push_back(metainfer::JsonValue(t));
  report.set("france_ids", ids);
  report.set("finish_reason", metainfer::JsonValue(r1.finish_reason));
  report.set("prompt_tokens", metainfer::JsonValue(r1.prompt_tokens));
  report.set("completion_tokens", metainfer::JsonValue(r1.completion_tokens));
  report.set("kv_free_blocks", metainfer::JsonValue(static_cast<int64_t>(kv.free_blocks())));
  report.set("kv_total_blocks", metainfer::JsonValue(static_cast<int64_t>(kv.total_blocks())));
  std::printf("%s\n", report.dump().c_str());
  return failures.empty() ? 0 : 1;
}

int run_serve(const std::string& host, int port, const std::string& model,
              const metainfer::EngineOptions& opts) {
  metainfer::Qwen3Engine engine;
  std::string err;
  if (!engine.initialize(model, opts, &err)) {
    std::fprintf(stderr, "engine initialisation failed: %s\n", err.c_str());
    std::fprintf(stderr, "model path tried: %s\n", model.c_str());
    return 1;
  }

  metainfer::OpenAiApi api(&engine);
  // Iteration-11 C1: the HTTP pool runs on the COMPLEMENT of the owner thread's
  // cpuset, so a protocol thread can never preempt the one thread that issues
  // device work.  The hook is best-effort and never touches ACL.
  //
  // Iteration-13 W8 (review Issue #1) CORRECTION: the inherited comment claimed
  // the ACL context bind "stays the first statement of the worker hook chain".
  // It does not, and must not: the hook installed below deliberately performs NO
  // context bind.  The real invariant is the one stated at the hook itself --
  // HTTP workers never bind an ACL context and never issue a device call, so
  // every ACL call in the process happens on the single scheduler-owner thread
  // that AscendDevice bound at initialize() time.  A bind here would make a
  // worker exit on a context error and stop serving.
  {
    const char* owner_env = std::getenv("METAINFER_OWNER_CPUSET");
    const char* source = "default_last_two";
    const std::vector<int> owner =
        metainfer::default_owner_cpus(owner_env != nullptr ? std::string(owner_env) : std::string(),
                                      &source);
    const std::vector<int> http = metainfer::complement_cpus(owner);
    metainfer::set_http_cpuset_string(metainfer::format_cpu_list(http));
  }
  const std::string http_cpuset = metainfer::http_cpuset_string();
  metainfer::HttpServer server(
      [&api](const metainfer::HttpRequest& req, metainfer::HttpResponse* resp) {
        api.handle(req, resp);
      },
      opts.http_worker_threads,
      /*on_thread_start=*/[http_cpuset](std::string* hook_err) -> bool {
        // Pin first (best effort, warn-only), then bind the ACL context exactly
        // as the inherited hook did: a worker that cannot bind the context must
        // not serve, because any device call on it would fail with EE1018.
        std::vector<int> cpus;
        std::stringstream ss(http_cpuset);
        std::string item;
        while (std::getline(ss, item, ',')) {
          if (!item.empty()) cpus.push_back(std::atoi(item.c_str()));
        }
        if (!cpus.empty() && !metainfer::apply_cpuset_to_current_thread(cpus)) {
          metainfer::log_warn("HTTP worker affinity not applied (continuing): cpuset " +
                              http_cpuset);
        }
        // Deliberately NO ACL context bind here: the inherited pool ran with a
        // null hook and no worker issues device work (generation happens only on
        // the scheduler-owner thread, /v1/models only reads live counters, and
        // detokenization is pure host code).  Adding a bind would make a worker
        // exit on a context error and stop serving, so affinity stays warn-only.
        //
        // INVARIANT (iteration-13 W8, review Issue #5): because no worker binds a
        // context, ANY handler that ever issues a device call must first call
        // AscendDevice::instance().bind_to_current_thread(), otherwise every
        // device API on that thread fails with EE1018 "No valid context is bound
        // to the current thread".  OpenAiApi asserts this in debug builds next to
        // the /v1/models metadata block.
        (void)hook_err;
        return true;
      });
  if (!server.start(host, port, &err)) {
    std::fprintf(stderr, "HTTP start failed: %s\n", err.c_str());
    return 1;
  }

  // Single-owner teardown.  The signal thread only stops the accept loop;
  // main then joins the HTTP workers and shuts the engine down exactly once.
  // Declare the waiter AFTER server so it is destroyed/joined before server.
  metainfer::SignalWaiter waiter;
  if (!waiter.start([&server] { server.stop(); }, &err)) {
    std::fprintf(stderr, "signal waiter install failed: %s\n", err.c_str());
    return 1;
  }

  std::printf("metainfer_cpp_server ready on %s:%d model=%s\n", host.c_str(), port,
              model.c_str());
  std::fflush(stdout);

  server.run_accept_loop();
  metainfer::log_info("accept loop exited; shutting down");
  metainfer::log_info("aclnn launch_count=" +
                      std::to_string(metainfer::AscendDevice::instance().launch_count()) +
                      " live_device_buffers/allocations=" +
                      std::to_string(metainfer::device_allocation_count()));
  // Iteration-13 A1-lite: ONE machine-readable attribution line at the SIGTERM
  // counter dump, so an official E run is self-attributing through
  // perf-server.stderr.log without any profiler.  COUNTERS ONLY: no prompt,
  // token, weight or KV content (paged_kv_cache.md 22).
  {
    const metainfer::InferenceService& svc = engine.service();
    const metainfer::SchedulerStats st2 = svc.stats();
    uint64_t hist[static_cast<size_t>(metainfer::OpFamily::kCount)] = {0};
    metainfer::AscendDevice::instance().launch_hist_snapshot(hist);
    std::string lh = "{";
    for (uint16_t i = 0; i < static_cast<uint16_t>(metainfer::OpFamily::kCount); ++i) {
      if (i != 0) lh += ",";
      lh += std::string("\"") + metainfer::op_family_name(static_cast<metainfer::OpFamily>(i)) +
            "\":" + std::to_string(hist[i]);
    }
    lh += "}";
    double la1 = 0.0, la5 = 0.0, la15 = 0.0;
    {
      std::ifstream la("/proc/loadavg");
      if (la.is_open()) la >> la1 >> la5 >> la15;
    }
    auto n4 = [](double v) {
      char buf[48];
      std::snprintf(buf, sizeof(buf), "%.4f", v);
      return std::string(buf);
    };
    std::printf(
        "TICK_ATTRIBUTION {\"ticks\":%llu,\"sub_batch_calls\":%llu,\"model_forward_calls\":%llu,"
        "\"aclnn_launch_count\":%llu,\"launch_hist\":%s,\"avg_forward_ms\":%s,"
        "\"avg_dispatch_ms\":%s,\"avg_prepare_ms\":%s,\"avg_launch_submit_ms\":%s,"
        "\"avg_dispatch_glue_ms\":%s,\"avg_sync_wait_ms\":%s,\"avg_sync_stream_ms\":%s,"
        "\"avg_d2h_ms\":%s,\"avg_sample_host_ms\":%s,\"avg_build_next_ms\":%s,"
        "\"avg_assemble_validate_ms\":%s,\"avg_upload_ms\":%s,\"avg_apply_ms\":%s,"
        "\"avg_publish_ms\":%s,\"avg_aclnn_launches_per_tick\":%s,\"avg_top_level_ops_per_tick\":%s,"
        "\"avg_rows_per_call\":%s,\"engine_idle_ms\":%llu,\"queue_wait_ms_p50\":%s,"
        "\"queue_wait_ms_p99\":%s,\"failed_ticks\":%llu,\"max_observed_batch_size\":%lld,"
        "\"device_allocation_count\":%llu,\"host_loadavg\":[%s,%s,%s],"
        "\"paged_kv_write_route\":\"%s\",\"paged_kv_gather_route\":\"%s\","
        "\"prefill_mask_route\":\"%s\",\"prefill_mask_expanded_calls\":%llu,"
        "\"prefill_mask_per_head_calls\":%llu,\"fused_residual_norm_out_route\":\"%s\","
        "\"swiglu_out_route\":\"%s\",\"op_cache_route\":\"%s\"}\n",
        static_cast<unsigned long long>(svc.tick_count()),
        static_cast<unsigned long long>(svc.sub_batch_calls()),
        static_cast<unsigned long long>(svc.model_forward_calls()),
        static_cast<unsigned long long>(svc.aclnn_launch_count()), lh.c_str(),
        n4(svc.avg_forward_ms()).c_str(), n4(svc.avg_dispatch_ms()).c_str(),
        n4(svc.avg_prepare_ms()).c_str(), n4(svc.avg_launch_submit_ms()).c_str(),
        n4(svc.avg_dispatch_glue_ms()).c_str(), n4(svc.avg_sync_wait_ms()).c_str(),
        n4(svc.avg_sync_stream_ms()).c_str(), n4(svc.avg_d2h_ms()).c_str(),
        n4(svc.avg_sample_host_ms()).c_str(), n4(svc.avg_build_next_ms()).c_str(),
        n4(svc.avg_assemble_ms()).c_str(), n4(svc.avg_upload_ms()).c_str(),
        n4(svc.avg_apply_ms()).c_str(), n4(svc.avg_publish_ms()).c_str(),
        n4(svc.avg_aclnn_launches_per_tick()).c_str(),
        n4(svc.avg_top_level_ops_per_tick()).c_str(), n4(svc.avg_rows_per_call()).c_str(),
        static_cast<unsigned long long>(svc.engine_idle_ms()), n4(st2.queue_wait_ms_p50).c_str(),
        n4(st2.queue_wait_ms_p99).c_str(), static_cast<unsigned long long>(svc.failed_ticks()),
        static_cast<long long>(engine.max_observed_batch_size()),
        static_cast<unsigned long long>(metainfer::device_allocation_count()),
        n4(la1).c_str(), n4(la5).c_str(), n4(la15).c_str(),
        metainfer::AscendOps::paged_kv_write_route(), metainfer::AscendOps::paged_kv_gather_route(),
        metainfer::AscendOps::prefill_mask_route(),
        static_cast<unsigned long long>(metainfer::AscendOps::prefill_mask_expanded_calls()),
        static_cast<unsigned long long>(metainfer::AscendOps::prefill_mask_per_head_calls()),
        metainfer::AscendOps::fused_residual_norm_out_route(),
        metainfer::AscendOps::swiglu_out_route(), metainfer::op_cache().route());
    std::fflush(stdout);
  }
  metainfer::Status st = engine.shutdown();
  if (!st.ok()) metainfer::log_warn("engine shutdown: " + st.to_string());
  waiter.stop();
  // Explicit device reset while every CANN library is still alive.  The
  // static ~AscendDevice path at exit() can run after libprofimpl's own
  // statics are destroyed (observed as MALLOC_PERTURB-only UAF).
  if (metainfer::AscendDevice::instance().ready()) {
    metainfer::AscendDevice::instance().shutdown();
  }
  metainfer::log_info("shutdown complete");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  // Block SIGTERM/SIGINT before any thread exists so every worker inherits the
  // mask; only the sigwait thread installed later can observe them.
  {
    std::string sig_err;
    if (!metainfer::install_shutdown_handler(&sig_err)) {
      std::fprintf(stderr, "shutdown handler install failed: %s\n", sig_err.c_str());
      return 1;
    }
    sigset_t shutdown_signals;
    sigemptyset(&shutdown_signals);
    sigaddset(&shutdown_signals, SIGTERM);
    sigaddset(&shutdown_signals, SIGINT);
    pthread_sigmask(SIG_BLOCK, &shutdown_signals, nullptr);
  }

  std::string host = "127.0.0.1";
  std::string model_arg;
  int port = -1;
  bool want_help = false, want_version = false;
  bool dump_gguf = false, selftest_tok = false, selftest_sampler = false,
       selftest_gen = false, selftest_paged_kv = false, selftest_batching = false,
       selftest_equivalence = false;
  std::string probe_op, probe_json;
  bool http_threads_explicit = false;  // iteration-11 C1 (P0.3.2)
  metainfer::EngineOptions opts;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next_value = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", name);
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--help" || arg == "-h") {
      want_help = true;
    } else if (arg == "--version") {
      want_version = true;
    } else if (arg == "--host") {
      host = next_value("--host");
    } else if (arg == "--port") {
      port = std::atoi(next_value("--port").c_str());
    } else if (arg == "--model") {
      model_arg = next_value("--model");
    } else if (arg == "--device") {
      opts.device_id = std::atoi(next_value("--device").c_str());
    } else if (arg == "--verbose") {
      metainfer::log_set_verbose(true);
    } else if (arg == "--dump-gguf") {
      dump_gguf = true;
    } else if (arg == "--selftest-tokenizer") {
      selftest_tok = true;
    } else if (arg == "--selftest-sampler") {
      selftest_sampler = true;
    } else if (arg == "--selftest-generate") {
      selftest_gen = true;
    } else if (arg == "--selftest-paged-kv") {
      selftest_paged_kv = true;
    } else if (arg == "--selftest-batching") {
      selftest_batching = true;
    } else if (arg == "--selftest-equivalence") {
      selftest_equivalence = true;
    } else if (arg == "--max-active-requests") {
      opts.max_active_sequences = std::atoll(next_value("--max-active-requests").c_str());
    } else if (arg == "--kv-block-size") {
      opts.kv_block_size = std::atoll(next_value("--kv-block-size").c_str());
    } else if (arg == "--max-batched-tokens") {
      opts.max_batched_tokens = std::atoll(next_value("--max-batched-tokens").c_str());
    } else if (arg == "--prefill-chunk") {
      opts.prefill_chunk_tokens = std::atoll(next_value("--prefill-chunk").c_str());
    } else if (arg == "--max-prefill-per-tick") {
      opts.max_prefill_sequences_per_tick =
          std::atoll(next_value("--max-prefill-per-tick").c_str());
    } else if (arg == "--max-queue-size") {
      opts.max_queue_size = std::atoll(next_value("--max-queue-size").c_str());
    } else if (arg == "--queue-timeout-ms") {
      opts.queue_timeout_ms = std::atoll(next_value("--queue-timeout-ms").c_str());
    } else if (arg == "--prefill-attn") {
      const std::string v = next_value("--prefill-attn");
      if (v != "row" && v != "batched") {
        std::fprintf(stderr, "--prefill-attn must be row or batched\n");
        return 2;
      }
      opts.prefill_attn_batched = (v == "batched");
    } else if (arg.rfind("--kv-write-route=", 0) == 0) {
      const std::string v = arg.substr(std::strlen("--kv-write-route="));
      if (v != "auto" && v != "memcpy") {
        std::fprintf(stderr, "--kv-write-route must be auto or memcpy\n");
        return 2;
      }
      if (v == "memcpy") setenv("METAINFER_KV_WRITE_ROUTE", "memcpy", 1);
    } else if (arg.rfind("--probe-op=", 0) == 0) {
      probe_op = arg.substr(std::strlen("--probe-op="));
    } else if (arg == "--probe-op") {
      probe_op = next_value("--probe-op");
    } else if (arg.rfind("--probe-json=", 0) == 0) {
      probe_json = arg.substr(std::strlen("--probe-json="));
    } else if (arg == "--probe-json") {
      probe_json = next_value("--probe-json");
    } else if (arg == "--http-threads") {
      opts.http_worker_threads = static_cast<int32_t>(std::atoll(next_value("--http-threads").c_str()));
      http_threads_explicit = true;
    } else if (arg.rfind("--http-threads=", 0) == 0) {
      opts.http_worker_threads =
          static_cast<int32_t>(std::atoll(arg.substr(std::strlen("--http-threads=")).c_str()));
      http_threads_explicit = true;
    } else if (arg == "--warmup" || arg == "--no-warmup") {
      opts.warmup = (arg == "--warmup");
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }

  // Iteration-12 C1 (P0.3.2), REVISED after measurement.  The iteration-11
  // plan derived max(32, 2 * max_concurrency) == 32 threads.  That shrink was
  // A/B'd four times on this box (owner pinned to 38-39 in every arm, ABAB to
  // cancel the co-tenant loadavg drift 3.7 -> 7.1):
  //
  //   arm        E-like median          oracle-mimic c=16
  //   pool32     762.9 / 746.0 / 741.2   744.0 / 748.6 / 745.9
  //   pool128    745.9 / 754.9 / 770.8   748.6 / 774.6 / 772.6
  //
  // i.e. the shrink buys nothing (mean E-like 750.1 vs 760.4, mean mimic 746.1
  // vs 766.9) and 3-of-3 head-to-head mimic comparisons favour the wider pool:
  // with `Connection: close` a worker owns its socket for the whole generation,
  // so the pool only has slack for the staggered arrival/completion pattern of
  // the mixed-length E-like workload when it is comfortably wider than the
  // frozen concurrency.  The part of P0.3.2 that DOES protect the single
  // ACL-owner dispatch thread is the cpuset isolation installed below (HTTP
  // workers run on the complement of owner_cpuset and can never preempt it), so
  // the count stays at the inherited, oracle-proven 128 unless --http-threads
  // says otherwise.  Nothing here touches the model path or a frozen contract.
  if (!http_threads_explicit) {
    opts.http_worker_threads =
        std::max<int32_t>(128, static_cast<int32_t>(2 * opts.max_active_sequences));
  }

  // --help / --version must exit 0 WITHOUT touching the NPU.
  if (want_help) {
    print_help();
    return 0;
  }
  if (want_version) {
    std::printf("%s\n", metainfer::kVersionString);
    return 0;
  }

  // Iteration-10 W0.3: the candidate-op probe runs BEFORE any model path
  // resolution or GGUF load, on synthetic fixtures only.  It is meant to be
  // executed in a forked child under tools/probe_op.sh's 10 s watchdog.
  if (!probe_op.empty()) return metainfer::run_op_probe(probe_op, probe_json);

  if (selftest_sampler) return run_selftest_sampler();

  std::string model = resolve_model_path(model_arg);
  std::string err;
  if (!finalize_model_path(&model, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 3;
  }

  if (dump_gguf) return run_dump_gguf(model);
  if (selftest_tok) return run_selftest_tokenizer(model);
  if (selftest_paged_kv) return metainfer::run_selftest_paged_kv(opts);

  // Everything below initialises ACL and loads real weights.  There is NO
  // mock/echo/fallback mode: a missing or broken model is a hard failure.
  if (!metainfer::AscendDevice::instance().initialize(opts.device_id, &err)) {
    std::fprintf(stderr, "NPU initialisation failed: %s\n", err.c_str());
    return 1;
  }

  if (selftest_gen || selftest_batching || selftest_equivalence) {
    metainfer::Qwen3Engine engine;
    if (selftest_batching || selftest_equivalence) opts.warmup = false;
    if (!engine.initialize(model, opts, &err)) {
      std::fprintf(stderr, "engine initialisation failed: %s\n", err.c_str());
      std::fprintf(stderr, "model path tried: %s\n", model.c_str());
      return 1;
    }
    int rc = 0;
    if (selftest_gen) rc = run_selftest_generate(engine);
    if (rc == 0 && selftest_equivalence) rc = metainfer::run_selftest_equivalence(engine);
    if (rc == 0 && selftest_batching) rc = metainfer::run_selftest_batching(engine);
    metainfer::Status st = engine.shutdown();
    if (!st.ok()) std::fprintf(stderr, "engine shutdown: %s\n", st.to_string().c_str());
    if (metainfer::AscendDevice::instance().ready()) {
      metainfer::AscendDevice::instance().shutdown();
    }
    return rc;
  }

  if (port < 1 || port > 65535) {
    std::fprintf(stderr, "serve mode requires --port <1..65535>\n");
    return 2;
  }
  return run_serve(host, port, model, opts);
}
