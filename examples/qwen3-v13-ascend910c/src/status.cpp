#include "metainfer/status.hpp"

#include <cstdarg>
#include <ctime>
#include <atomic>

namespace metainfer {

namespace {
bool g_verbose = false;
}

void log_set_verbose(bool verbose) { g_verbose = verbose; }
bool log_verbose() { return g_verbose; }

void log_msg(LogLevel level, const std::string& text) {
  const char* tag = "info";
  switch (level) {
    case LogLevel::kWarn: tag = "warn"; break;
    case LogLevel::kError: tag = "error"; break;
    default: break;
  }
  std::fprintf(stderr, "[metainfer][%s] %s\n", tag, text.c_str());
  std::fflush(stderr);
}

bool set_error(std::string* err, const std::string& message) {
  if (err != nullptr) *err = message;
  return false;
}

const char* status_code_name(StatusCode code) {
  switch (code) {
    case StatusCode::kOk: return "Ok";
    case StatusCode::kInvalidArgument: return "InvalidArgument";
    case StatusCode::kOutOfRange: return "OutOfRange";
    case StatusCode::kResourceExhausted: return "ResourceExhausted";
    case StatusCode::kBackendError: return "BackendError";
    case StatusCode::kInternal: return "Internal";
    case StatusCode::kUnavailable: return "Unavailable";
    case StatusCode::kCancelled: return "Cancelled";
  }
  return "Unknown";
}

namespace {
std::atomic<uint64_t> g_device_allocations{0};
}  // namespace

uint64_t device_allocation_count() { return g_device_allocations.load(); }
void bump_device_allocation_count() { g_device_allocations.fetch_add(1); }

}  // namespace metainfer
