#include "metainfer/http_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <cerrno>
#include <ctime>

#include "metainfer/status.hpp"

namespace metainfer {

namespace {

volatile sig_atomic_t g_shutdown_requested = 0;

void shutdown_signal_handler(int) { g_shutdown_requested = 1; }

std::string reason_phrase(int status) {
  switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 503: return "Service Unavailable";
    default: return "Status";
  }
}

// Reads until `predicate` is satisfied or the cap is exceeded.  Returns false
// on disconnect/timeout/overflow.
bool recv_until(int fd, std::string* buf, size_t cap, bool* overflowed,
                const std::function<bool(const std::string&)>& predicate) {
  *overflowed = false;
  char chunk[8192];
  while (!predicate(*buf)) {
    if (buf->size() > cap) {
      *overflowed = true;
      return false;
    }
    const ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
    if (n <= 0) return false;  // 0 = peer closed, <0 = timeout/error (SO_RCVTIMEO set)
    buf->append(chunk, static_cast<size_t>(n));
  }
  return true;
}

}  // namespace

HttpServer::HttpServer(HttpHandler handler, int worker_threads, ThreadStartHook on_thread_start)
    : handler_(std::move(handler)), on_thread_start_(std::move(on_thread_start)) {
  // Members are fully constructed here, so the workers spawned below may
  // safely read handler_ / on_thread_start_ / the queue state.
  for (int i = 0; i < worker_threads; ++i) workers_.emplace_back([this] { worker_loop(); });
}

HttpServer::~HttpServer() {
  stop();
  if (!workers_joined_.load()) {
    workers_joined_.store(true);
    for (std::thread& t : workers_) {
      if (t.joinable()) t.join();
    }
  }
  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
}

bool HttpServer::start(const std::string& host, int port, std::string* err) {
  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) return set_error(err, "socket() failed: " + std::string(std::strerror(errno)));

  int opt = 1;
  ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (host.empty() || host == "0.0.0.0") {
    addr.sin_addr.s_addr = INADDR_ANY;
  } else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
    return set_error(err, "invalid bind host: " + host);
  }
  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    return set_error(err, "bind(127.0.0.1:" + std::to_string(port) +
                              ") failed: " + std::strerror(errno) +
                              " (address in use -> pick another port; do NOT kill the holder)");
  }
  if (::listen(listen_fd_, 128) != 0) {
    return set_error(err, "listen() failed: " + std::string(std::strerror(errno)));
  }
  log_info("HTTP server listening on " + host + ":" + std::to_string(port));
  return true;
}

void HttpServer::stop() {
  const bool already = stop_.exchange(true);
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);  // unblocks accept(); fd closed in dtor
  }
  queue_cv_.notify_all();
  (void)already;
}

void HttpServer::run_accept_loop() {
  while (!stop_.load()) {
    pollfd pfd{listen_fd_, POLLIN, 0};
    const int prc = ::poll(&pfd, 1, 200);
    if (shutdown_requested()) {
      log_info("shutdown signal observed; stopping server");
      stop();
      break;
    }
    if (prc < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (prc == 0) continue;  // timeout: re-check stop_
    const int fd = static_cast<int>(::accept(listen_fd_, nullptr, nullptr));
    if (fd < 0) {
      if (stop_.load()) break;  // stop() shutdown()s the listen fd -> accept error
      if (errno == EINTR || errno == EAGAIN || errno == ECONNABORTED) continue;
      log_warn(std::string("accept() failed: ") + std::strerror(errno));
      continue;
    }
    // Iteration-11 C1 (P0.3.2): disable Nagle on the accepted socket.  A chat
    // completion response is one small JSON document written in a single send
    // loop; with Nagle on, the final short segment can sit for up to 40 ms
    // waiting for an ACK, which the client measures as generation latency.
    // Failure is not an error: the socket simply keeps the inherited behaviour.
    {
      int nodelay = 1;
      if (::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay)) != 0) {
        log_debug(std::string("TCP_NODELAY not set on the accepted socket: ") +
                  std::strerror(errno));
      }
    }
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      pending_.push_back(fd);
    }
    queue_cv_.notify_one();
  }
  // Wake workers so they observe stop_ and drain.
  queue_cv_.notify_all();
  workers_joined_.store(true);
  for (std::thread& t : workers_) {
    if (t.joinable()) t.join();
  }
}

void HttpServer::worker_loop() {
  // FIRST statement: give the thread whatever binding it needs before it can
  // serve.  For ACL this is aclrtSetCurrentContext — without it every device
  // call on this thread fails with EE1018 ("No valid context is bound to the
  // current thread"), which is exactly how iteration #3 returned HTTP 500 for
  // all 9 oracle cases while the main-thread numeric tests passed.
  if (on_thread_start_) {
    std::string hook_err;
    if (!on_thread_start_(&hook_err)) {
      log_error("worker thread start hook failed; this worker will not serve requests: " +
                hook_err);
      return;
    }
  }
  for (;;) {
    int fd = -1;
    bool stopping = false;
    {
      std::unique_lock<std::mutex> lock(queue_mutex_);
      queue_cv_.wait(lock, [this] { return !pending_.empty() || stop_.load(); });
      stopping = stop_.load();
      if (!pending_.empty()) {
        fd = pending_.front();
        pending_.pop_front();
      } else if (stopping) {
        return;
      }
    }
    if (fd < 0) continue;
    if (stopping) {
      // Bounded shutdown: do not start new generations after stop; in-flight
      // requests (already inside handle_connection) finish normally.
      ::close(fd);
      continue;
    }
    handle_connection(fd);
  }
}

bool HttpServer::read_request(int fd, HttpRequest* req, HttpResponse* early_err) {
  timeval tv{60, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

  std::string head;
  bool overflowed = false;
  const bool ok = recv_until(
      fd, &head, kMaxHeaderBytes, &overflowed,
      [](const std::string& b) { return b.find("\r\n\r\n") != std::string::npos; });
  if (!ok) {
    if (overflowed) {
      early_err->status = 413;
      early_err->body = R"({"error":{"message":"request header too large","type":"invalid_request_error","code":"header_too_large"}})";
      return false;
    }
    return false;  // disconnect/timeout: close silently
  }
  if (head.size() > kMaxHeaderBytes) {
    early_err->status = 413;
    early_err->body = R"({"error":{"message":"request header too large","type":"invalid_request_error","code":"header_too_large"}})";
    return false;
  }

  const size_t head_end = head.find("\r\n\r\n");
  const std::string header_block = head.substr(0, head_end);
  std::string rest = head.substr(head_end + 4);

  // Request line.
  size_t line_end = header_block.find("\r\n");
  const std::string request_line = header_block.substr(0, line_end);
  {
    size_t sp1 = request_line.find(' ');
    if (sp1 == std::string::npos) {
      early_err->status = 400;
      early_err->body = R"({"error":{"message":"malformed request line","type":"invalid_request_error","code":"bad_request"}})";
      return false;
    }
    size_t sp2 = request_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) sp2 = request_line.size();
    req->method = request_line.substr(0, sp1);
    req->target = request_line.substr(sp1 + 1, sp2 - sp1 - 1);
  }

  // Headers (names case-insensitive).
  int64_t content_length = -1;
  bool chunked = false;
  size_t pos = (line_end == std::string::npos) ? header_block.size() : line_end + 2;
  while (pos < header_block.size()) {
    size_t eol = header_block.find("\r\n", pos);
    if (eol == std::string::npos) eol = header_block.size();
    const std::string line = header_block.substr(pos, eol - pos);
    const size_t colon = line.find(':');
    if (colon != std::string::npos) {
      std::string name = line.substr(0, colon);
      for (char& c : name) c = static_cast<char>(::tolower(static_cast<unsigned char>(c)));
      std::string value = line.substr(colon + 1);
      const size_t b = value.find_first_not_of(" \t");
      if (b != std::string::npos) value = value.substr(b);
      if (name == "content-length") content_length = std::strtoll(value.c_str(), nullptr, 10);
      if (name == "transfer-encoding" && value.find("chunked") != std::string::npos) chunked = true;
    }
    pos = eol + 2;
  }

  if (chunked) {
    early_err->status = 501;
    early_err->body = R"({"error":{"message":"chunked request bodies are not supported; send Content-Length","type":"invalid_request_error","code":"chunked_not_supported"}})";
    return false;
  }
  if (content_length > static_cast<int64_t>(kMaxBodyBytes)) {
    early_err->status = 413;
    early_err->body = R"({"error":{"message":"request body too large","type":"invalid_request_error","code":"body_too_large"}})";
    return false;
  }

  req->body = std::move(rest);
  if (content_length > 0) {
    while (static_cast<int64_t>(req->body.size()) < content_length) {
      char buf[16384];
      const size_t want = static_cast<size_t>(
          std::min<int64_t>(static_cast<int64_t>(sizeof(buf)),
                            content_length - static_cast<int64_t>(req->body.size())));
      const ssize_t n = ::recv(fd, buf, want, 0);
      if (n <= 0) {
        early_err->status = 400;
        early_err->body = R"({"error":{"message":"truncated request body","type":"invalid_request_error","code":"truncated_body"}})";
        return false;
      }
      req->body.append(buf, static_cast<size_t>(n));
    }
    if (static_cast<int64_t>(req->body.size()) > content_length) {
      req->body.resize(static_cast<size_t>(content_length));
    }
  } else if (content_length < 0 && (req->method == "POST" || req->method == "PUT")) {
    early_err->status = 400;
    early_err->body = R"({"error":{"message":"POST requires Content-Length","type":"invalid_request_error","code":"missing_content_length"}})";
    return false;
  }
  return true;
}

bool HttpServer::send_all(int fd, const std::string& data) {
  size_t sent = 0;
  while (sent < data.size()) {
    const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    sent += static_cast<size_t>(n);
  }
  return true;
}

std::string HttpServer::status_line(int status) {
  return "HTTP/1.1 " + std::to_string(status) + " " + reason_phrase(status);
}

void HttpServer::handle_connection(int fd) {
  HttpRequest req;
  HttpResponse resp;
  HttpResponse early_err;
  early_err.status = 0;

  const bool parsed = read_request(fd, &req, &early_err);
  if (!parsed) {
    if (early_err.status != 0) {
      std::string out = status_line(early_err.status) + "\r\n" +
                        "Content-Type: application/json; charset=utf-8\r\n" +
                        "Content-Length: " + std::to_string(early_err.body.size()) + "\r\n" +
                        "Connection: close\r\n\r\n" + early_err.body;
      send_all(fd, out);
    }
    ::close(fd);
    return;
  }

  resp.status = 200;
  try {
    handler_(req, &resp);
  } catch (const std::exception& e) {
    resp.status = 500;
    resp.body = std::string(R"({"error":{"message":")") + "internal handler exception" +
                R"(","type":"internal_error","code":"handler_exception"}})";
    log_error(std::string("handler exception: ") + e.what());
  }

  if (resp.stream && resp.status == 200) {
    std::string head = status_line(200) + "\r\n" +
                       "Content-Type: " + resp.content_type + "\r\n" +
                       "Cache-Control: no-cache\r\n";
    for (const auto& h : resp.extra_headers) head += h.first + ": " + h.second + "\r\n";
    head += "Connection: close\r\n";
    head += "Transfer-Encoding: chunked\r\n\r\n";
    if (send_all(fd, head)) {
      auto sink = [fd](const std::string& data) -> bool {
        if (data.empty()) return true;
        char lenbuf[32];
        std::snprintf(lenbuf, sizeof(lenbuf), "%zx", data.size());
        const std::string chunk = std::string(lenbuf) + "\r\n" + data + "\r\n";
        return send_all(fd, chunk);
      };
      try {
        resp.stream_body(sink);
      } catch (const std::exception& e) {
        log_error(std::string("stream handler exception: ") + e.what());
      }
      send_all(fd, "0\r\n\r\n");
    }
    ::close(fd);
    return;
  }

  std::string out = status_line(resp.status) + "\r\n" +
                    "Content-Type: " + resp.content_type + "\r\n";
  for (const auto& h : resp.extra_headers) out += h.first + ": " + h.second + "\r\n";
  out += "Content-Length: " + std::to_string(resp.body.size()) + "\r\n";
  out += "Connection: close\r\n\r\n";
  out += resp.body;
  send_all(fd, out);
  ::close(fd);
}

bool install_shutdown_handler(std::string* err) {
  struct sigaction action {};
  action.sa_handler = shutdown_signal_handler;
  sigemptyset(&action.sa_mask);
  action.sa_flags = 0;
  if (::sigaction(SIGTERM, &action, nullptr) != 0 ||
      ::sigaction(SIGINT, &action, nullptr) != 0) {
    return set_error(err, "sigaction(SIGTERM/SIGINT) failed: " + std::string(std::strerror(errno)));
  }
  return true;
}

bool shutdown_requested() { return g_shutdown_requested != 0; }

SignalWaiter::~SignalWaiter() { stop(); }

bool SignalWaiter::start(const std::function<void()>& on_stop, std::string* err) {
  if (thread_.joinable()) return set_error(err, "signal waiter already started");
  sigset_t set;
  sigemptyset(&set);
  sigaddset(&set, SIGTERM);
  sigaddset(&set, SIGINT);
  const int rc = pthread_sigmask(SIG_BLOCK, &set, nullptr);
  if (rc != 0) {
    return set_error(err, "pthread_sigmask failed: " + std::string(std::strerror(rc)));
  }
  stop_.store(false);
  thread_ = std::thread([this, set, on_stop]() {
    while (!stop_.load()) {
      timespec timeout{};
      timeout.tv_sec = 0;
      timeout.tv_nsec = 100 * 1000 * 1000;  // 100 ms bounded poll
      const int sig = sigtimedwait(&set, nullptr, &timeout);
      if (sig == SIGTERM || sig == SIGINT) {
        log_info("received signal " + std::to_string(sig) + "; stopping server");
        if (on_stop) on_stop();
        stop_.store(true);
        break;
      }
      if (sig < 0 && errno != EAGAIN && errno != EINTR) break;
    }
  });
  return true;
}

void SignalWaiter::stop() {
  stop_.store(true);
  if (thread_.joinable()) thread_.join();
}

}  // namespace metainfer
