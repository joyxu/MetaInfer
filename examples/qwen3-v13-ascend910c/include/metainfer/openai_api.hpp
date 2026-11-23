#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "metainfer/engine.hpp"
#include "metainfer/http_server.hpp"

namespace metainfer {

// OpenAI-compatible JSON layer.  Pure protocol translation: validation, request
// mapping, response shaping and /v1/models runtime evidence.  It owns no
// numeric state, never touches the KV cache and never runs a forward: requests
// are submitted to the scheduler-owner thread and drained from their own
// bounded channel.
class OpenAiApi {
 public:
  explicit OpenAiApi(Qwen3Engine* engine) : engine_(engine) {}

  // Routes:
  //   GET  /v1/models             -> 200 model list + live metainfer evidence
  //   POST /v1/chat/completions   -> 200 chat.completion (or text/event-stream)
  //   POST /v1/completions        -> 200 text_completion (or text/event-stream)
  //   GET  /health                -> 200 status
  //   known path, wrong method    -> 405; unknown path -> 404
  //   bounded queue saturated     -> 503 + Retry-After
  void handle(const HttpRequest& req, HttpResponse* resp);

 private:
  struct Submitted {
    int status = 200;
    uint64_t request_id = 0;
    int32_t prompt_tokens = 0;
    std::vector<int32_t> prompt_ids;
    std::shared_ptr<RequestChannel> channel;
    std::string type = "invalid_request_error";
    std::string code = "request_rejected";
  };

  void handle_models(HttpResponse* resp);
  void handle_chat(const std::string& body, HttpResponse* resp);
  void handle_completions(const std::string& body, HttpResponse* resp);
  Submitted submit_common(const GenerateRequest& greq, std::string* err);
  static void error_response(HttpResponse* resp, int status, const std::string& message,
                             const std::string& type, const std::string& code);

  Qwen3Engine* engine_;
  int64_t request_counter_ = 0;
  std::mutex counter_mutex_;
};

}  // namespace metainfer
