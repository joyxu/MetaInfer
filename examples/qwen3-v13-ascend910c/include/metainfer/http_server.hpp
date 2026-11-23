#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <thread>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace metainfer {

struct HttpRequest {
  std::string method;
  std::string target;   // raw path (query string stripped by the router)
  std::string body;
};

struct HttpResponse {
  int status = 200;
  std::string content_type = "application/json; charset=utf-8";
  std::string body;
  // Extra response headers (e.g. Retry-After on a 503 saturation response).
  std::vector<std::pair<std::string, std::string>> extra_headers;

  // When set, the server sends a chunked (SSE) response and invokes
  // stream_body with a sink that frames each string as one HTTP chunk.
  // The sink returns false when the peer has gone away.
  using StreamSink = std::function<bool(const std::string& data)>;
  bool stream = false;
  std::function<void(const StreamSink&)> stream_body;
};

using HttpHandler = std::function<void(const HttpRequest&, HttpResponse*)>;

// Invoked as the FIRST statement of every worker thread.  Returns false (with
// `err` set) when the thread cannot be made able to serve requests — e.g. it
// failed to bind the ACL context, in which case any device call would fail.
// A worker whose hook fails logs and exits without serving.
using ThreadStartHook = std::function<bool(std::string* err)>;

// Minimal POSIX HTTP/1.1 server: socket/bind/listen, poll-based accept loop
// with a bounded worker pool, Content-Length body loop, header/body caps.
// One request per connection (Connection: close).
//
// Stop propagation is a single provable chain: a dedicated sigwait thread
// receives SIGTERM/SIGINT (blocked in main before any thread starts) and
// calls stop(), which sets the atomic stop flag and shutdown()s the listen
// socket, unblocking accept().  No second, unsynchronised stop variable.
class HttpServer {
 public:
  HttpServer(HttpHandler handler, int worker_threads = 4,
             ThreadStartHook on_thread_start = nullptr);
  ~HttpServer();
  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;

  bool start(const std::string& host, int port, std::string* err);
  void run_accept_loop();   // returns after stop() or a shutdown signal
  void stop();              // idempotent; safe from the sigwait thread
  bool stopped() const { return stop_.load(); }

  static constexpr size_t kMaxHeaderBytes = 64 * 1024;
  static constexpr size_t kMaxBodyBytes = 1024 * 1024;

 private:
  void worker_loop();
  void handle_connection(int fd);
  static bool read_request(int fd, HttpRequest* req, HttpResponse* early_err);
  static bool send_all(int fd, const std::string& data);
  static std::string status_line(int status);

  HttpHandler handler_;
  ThreadStartHook on_thread_start_;
  int listen_fd_ = -1;
  std::atomic<bool> stop_{false};
  std::atomic<bool> workers_joined_{false};

  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  std::deque<int> pending_;
  std::vector<std::thread> workers_;
};

// Joinable SIGTERM/SIGINT waiter.  The signal thread only calls the minimal
// on_stop callback (normally HttpServer::stop()); it never touches the engine.
// The destructor/stop() joins the thread, so no detached thread can outlive
// HttpServer or Qwen3Engine.
class SignalWaiter {
 public:
  SignalWaiter() = default;
  ~SignalWaiter();
  SignalWaiter(const SignalWaiter&) = delete;
  SignalWaiter& operator=(const SignalWaiter&) = delete;
  bool start(const std::function<void()>& on_stop, std::string* err);
  void stop();

 private:
  std::thread thread_;
  std::atomic<bool> stop_{false};
};

// Process-wide SIGTERM/SIGINT handler.  Installed before any thread exists so
// it also runs when a runtime-created thread (ACL) happens to have the signal
// unblocked.  The accept loop polls shutdown_requested().
bool install_shutdown_handler(std::string* err);
bool shutdown_requested();

}  // namespace metainfer
