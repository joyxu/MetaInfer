#pragma once

#include <cstdio>
#include <cstdint>
#include <string>
#include <utility>

namespace metainfer {

// Minimal logging helpers.  Everything goes to stderr so that stdout stays
// clean for machine-readable reports (--dump-gguf, --json, ...).
enum class LogLevel { kInfo, kWarn, kError };

void log_set_verbose(bool verbose);
bool log_verbose();
void log_msg(LogLevel level, const std::string& text);

inline void log_info(const std::string& t) { log_msg(LogLevel::kInfo, t); }
inline void log_warn(const std::string& t) { log_msg(LogLevel::kWarn, t); }
inline void log_error(const std::string& t) { log_msg(LogLevel::kError, t); }
inline void log_debug(const std::string& t) {
  if (log_verbose()) log_msg(LogLevel::kInfo, t);
}

// Sets an error string (only when non-null) and returns false.
bool set_error(std::string* err, const std::string& message);

// Fixed identity strings reported by /v1/models.
constexpr const char* kModelId = "qwen3-1.7b";
constexpr const char* kVersionString = "metainfer-cpp 2.0 (qwen3-1.7b, ascend-910c, cann-9.2.0, paged-kv+continuous-batching)";

// Error taxonomy shared by the paged KV manager, the continuous scheduler and
// the inference service (paged_kv_cache.md §22).  Carries context only: never
// prompt text, token contents, weights or KV data.
enum class StatusCode {
  kOk = 0,
  kInvalidArgument,
  kOutOfRange,
  kResourceExhausted,
  kBackendError,
  kInternal,
  kUnavailable,
  kCancelled,
};

const char* status_code_name(StatusCode code);

struct Status {
  StatusCode code = StatusCode::kOk;
  std::string message;

  bool ok() const { return code == StatusCode::kOk; }
  static Status Ok() { return Status{}; }
  static Status Make(StatusCode c, std::string m) {
    Status s;
    s.code = c;
    s.message = std::move(m);
    return s;
  }
  std::string to_string() const {
    return ok() ? std::string("ok") : std::string(status_code_name(code)) + ": " + message;
  }
};

// Process-wide count of DeviceBuffer allocations.  Steady-state serving must
// not grow it (paged_kv_cache.md §27: no per-request device allocation).
uint64_t device_allocation_count();
void bump_device_allocation_count();

}  // namespace metainfer
