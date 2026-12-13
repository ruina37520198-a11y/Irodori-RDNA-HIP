#pragma once

#include "rdna_ird_engine.cuh"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
  #include <winsock2.h>
  #include <ws2tcpip.h>
  using ird_sock_t = SOCKET;
  static constexpr ird_sock_t IRD_INVALID_SOCK = INVALID_SOCKET;
  inline void ird_close_sock(ird_sock_t s) { if (s != INVALID_SOCKET) closesocket(s); }
#else
  #include <sys/socket.h>
  #include <netinet/in.h>
  #include <netinet/tcp.h>
  #include <arpa/inet.h>
  #include <fcntl.h>
  #include <poll.h>
  #include <cerrno>
  #include <unistd.h>
  using ird_sock_t = int;
  static constexpr ird_sock_t IRD_INVALID_SOCK = -1;
  inline void ird_close_sock(ird_sock_t s) { if (s >= 0) close(s); }
#endif

inline bool ird_set_nonblocking(ird_sock_t s) {
#ifdef _WIN32
    u_long mode = 1;
    return ioctlsocket(s, FIONBIO, &mode) == 0;
#else
    int flags = fcntl(s, F_GETFL, 0);
    return flags >= 0 && fcntl(s, F_SETFL, flags | O_NONBLOCK) == 0;
#endif
}

inline bool ird_sock_would_block() {
#ifdef _WIN32
    int e = WSAGetLastError();
    return e == WSAEWOULDBLOCK || e == WSAEINTR;
#else
    return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;
#endif
}

inline bool ird_wait_eintr() {
#ifdef _WIN32
    return WSAGetLastError() == WSAEINTR;
#else
    return errno == EINTR;
#endif
}

// Wait for socket readability (for_write=false) or writability (for_write=true) without POSIX FD_SETSIZE UB!
// Returns >0 ready, 0 timeout, <0 unrecoverable error (retries EINTR against wait_ms budget).
inline int ird_wait_sock(ird_sock_t s, bool for_write, int wait_ms) {
#ifdef _WIN32
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(s, &fds);
    timeval tv{wait_ms / 1000, (wait_ms % 1000) * 1000};
    int r = select(0, for_write ? nullptr : &fds, for_write ? &fds : nullptr, nullptr, &tv);
    if (r < 0 && ird_wait_eintr()) return 0;
    return r;
#else
    pollfd pfd{};
    pfd.fd = s;
    pfd.events = for_write ? POLLOUT : POLLIN;
    int r = poll(&pfd, 1, wait_ms);
    if (r < 0 && errno == EINTR) return 0;
    return r;
#endif
}

// ============================================================================
// Lightweight OpenAI-Compatible Speech HTTP Server for rdna_irodori.exe
// Endpoints:
//   GET  /healthz
//   GET  /v1/models
//   POST /v1/audio/speech  (OpenAI + extended fields: input, voice, speed, instructions,
//                           seed, num_steps, cfg_scale_*, voice_caption, lora_scale, trim_tail)
// ============================================================================

namespace ird_http {

inline std::atomic<bool> g_stop_flag{false};

#ifdef _WIN32
inline BOOL WINAPI ctrl_handler(DWORD sig) {
    if (sig == CTRL_C_EVENT || sig == CTRL_BREAK_EVENT || sig == CTRL_CLOSE_EVENT) {
        g_stop_flag.store(true);
        return TRUE;
    }
    return FALSE;
}
#endif

// Minimal RFC 8259 JSON flat-object parser for /v1/audio/speech requests
struct JsonReq {
    std::string input;
    std::string voice;
    std::string instructions;   // maps to style_caption
    std::string style_caption;  // alias
    std::string voice_caption;
    std::string response_format = "wav";
    float speed = 1.0f;         // maps to duration_scale (speed > 1 => shorter duration_scale = 1/speed!)
    float duration_scale = 0.0f;// explicit override if > 0
    float seconds = 0.0f;
    int   num_steps = 0;        // 0 => default (40 for RF, 4 for MF)
    uint32_t seed = 0;
    bool  has_seed = false;
    float cfg_scale_text = -1.0f;
    float cfg_scale_speaker = -1.0f;
    float cfg_scale_voice = -1.0f;
    float cfg_scale_style = -1.0f;
    float cfg_scale_tag = -1.0f;
    float lora_scale = -1.0f;
    bool  has_lora_scale = false;
    bool  trim_tail = true;
};

inline bool parse_json_string(const std::string& s, size_t& p, std::string& out) {
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    out.clear();
    while (p < s.size()) {
        char c = s[p++];
        if (c == '"') return true;
        if ((unsigned char)c < 0x20) return false;
        if (c == '\\') {
            if (p >= s.size()) return false;
            char e = s[p++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (p + 4 > s.size()) return false;
                    uint32_t cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[p++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (uint32_t)(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (uint32_t)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (uint32_t)(h - 'A' + 10);
                        else return false;
                    }
                    // Strict RFC 8259 UTF-16 surrogate pair handling (peek before advancing, reject lone surrogates!)
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (p + 6 > s.size() || s[p] != '\\' || s[p + 1] != 'u') return false;
                        size_t lp = p + 2;
                        uint32_t lo = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s[lp++];
                            lo <<= 4;
                            if (h >= '0' && h <= '9') lo |= (uint32_t)(h - '0');
                            else if (h >= 'a' && h <= 'f') lo |= (uint32_t)(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') lo |= (uint32_t)(h - 'A' + 10);
                            else return false;
                        }
                        if (lo < 0xDC00u || lo > 0xDFFFu) return false;
                        p = lp;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        return false;
                    }
                    ird_tok::append_codepoint_utf8(out, cp);
                    break;
                }
                default: return false;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

inline void skip_ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
}

inline bool skip_json_number(const std::string& s, size_t& p) {
    if (p >= s.size()) return false;
    if (s[p] == '-') ++p;
    if (p >= s.size()) return false;
    if (s[p] == '0') {
        ++p;
    } else if (s[p] >= '1' && s[p] <= '9') {
        while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
    } else {
        return false;
    }
    if (p < s.size() && s[p] == '.') {
        ++p;
        if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
        while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
    }
    if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
        ++p;
        if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
        if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
        while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
    }
    return true;
}

inline bool skip_json_val(const std::string& s, size_t& p, int depth = 0) {
    if (depth > 64) return false;
    skip_ws(s, p);
    if (p >= s.size()) return false;
    if (s[p] == '"') { std::string tmp; return parse_json_string(s, p, tmp); }
    if (s[p] == '{') {
        ++p;
        skip_ws(s, p);
        if (p < s.size() && s[p] == '}') { ++p; return true; }
        for (;;) {
            skip_ws(s, p);
            std::string tmp;
            if (!parse_json_string(s, p, tmp)) return false;
            skip_ws(s, p);
            if (p >= s.size() || s[p] != ':') return false;
            ++p;
            if (!skip_json_val(s, p, depth + 1)) return false;
            skip_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            if (p < s.size() && s[p] == '}') { ++p; return true; }
            return false;
        }
    }
    if (s[p] == '[') {
        ++p;
        skip_ws(s, p);
        if (p < s.size() && s[p] == ']') { ++p; return true; }
        for (;;) {
            if (!skip_json_val(s, p, depth + 1)) return false;
            skip_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            if (p < s.size() && s[p] == ']') { ++p; return true; }
            return false;
        }
    }
    if (s.compare(p, 4, "true") == 0)  { p += 4; return true; }
    if (s.compare(p, 5, "false") == 0) { p += 5; return true; }
    if (s.compare(p, 4, "null") == 0)  { p += 4; return true; }
    return skip_json_number(s, p);
}

inline bool parse_speech_json(const std::string& body, JsonReq& req) {
    if (!ird_is_valid_utf8(body)) return false;
    size_t p = 0;
    skip_ws(body, p);
    if (p >= body.size() || body[p] != '{') return false;
    ++p;
    skip_ws(body, p);
    if (p < body.size() && body[p] == '}') {
        ++p;
        skip_ws(body, p);
        return p == body.size();
    }

    auto read_num = [&](double& val) -> bool {
        skip_ws(body, p);
        size_t st = p;
        while (p < body.size() && (std::isdigit((unsigned char)body[p]) || body[p] == '-' || body[p] == '+' || body[p] == '.' || body[p] == 'e' || body[p] == 'E')) ++p;
        if (p == st) return false;
        std::string tok = body.substr(st, p - st);
        try {
            size_t idx = 0;
            val = std::stod(tok, &idx);
            return idx == tok.size() && std::isfinite(val);
        } catch (...) { return false; }
    };

    bool closed = false;
    while (p < body.size()) {
        skip_ws(body, p);
        std::string key;
        if (!parse_json_string(body, p, key)) return false;
        skip_ws(body, p);
        if (p >= body.size() || body[p] != ':') return false;
        ++p;
        skip_ws(body, p);
        if (p >= body.size()) return false;

        if (body.compare(p, 4, "null") == 0) {
            p += 4;
        } else if (key == "input" || key == "text") {
            if (!parse_json_string(body, p, req.input)) return false;
        } else if (key == "voice") {
            if (!parse_json_string(body, p, req.voice)) return false;
        } else if (key == "instructions") {
            if (!parse_json_string(body, p, req.instructions)) return false;
        } else if (key == "style_caption") {
            if (!parse_json_string(body, p, req.style_caption)) return false;
        } else if (key == "voice_caption") {
            if (!parse_json_string(body, p, req.voice_caption)) return false;
        } else if (key == "response_format") {
            if (!parse_json_string(body, p, req.response_format)) return false;
        } else if (key == "speed") {
            double v; if (!read_num(v)) return false; req.speed = (float)v;
        } else if (key == "duration_scale") {
            double v; if (!read_num(v) || v < 0.0 || v > 10.0) return false; req.duration_scale = (float)v;
        } else if (key == "seconds") {
            double v; if (!read_num(v) || v < 0.0 || v > 120.0) return false; req.seconds = (float)v;
        } else if (key == "num_steps") {
            double v; if (!read_num(v) || v < 0.0 || v > 200.0 || std::floor(v) != v) return false; req.num_steps = (int)v;
        } else if (key == "seed") {
            double v; if (!read_num(v) || v < 0.0 || v > 4294967295.0 || std::floor(v) != v) return false; req.seed = (uint32_t)v; req.has_seed = true;
        } else if (key == "cfg_scale_text") {
            double v; if (!read_num(v) || v < 0.0 || v > 30.0) return false; req.cfg_scale_text = (float)v;
        } else if (key == "cfg_scale_speaker") {
            double v; if (!read_num(v) || v < 0.0 || v > 30.0) return false; req.cfg_scale_speaker = (float)v;
        } else if (key == "cfg_scale_voice") {
            double v; if (!read_num(v) || v < 0.0 || v > 30.0) return false; req.cfg_scale_voice = (float)v;
        } else if (key == "cfg_scale_style") {
            double v; if (!read_num(v) || v < 0.0 || v > 30.0) return false; req.cfg_scale_style = (float)v;
        } else if (key == "cfg_scale_tag") {
            double v; if (!read_num(v) || v < 0.0 || v > 30.0) return false; req.cfg_scale_tag = (float)v;
        } else if (key == "lora_scale") {
            double v; if (!read_num(v) || v < 0.0 || v > 4.0) return false; req.lora_scale = (float)v; req.has_lora_scale = true;
        } else if (key == "trim_tail") {
            if (body.compare(p, 4, "true") == 0) { req.trim_tail = true; p += 4; }
            else if (body.compare(p, 5, "false") == 0) { req.trim_tail = false; p += 5; }
            else return false;
        } else {
            if (!skip_json_val(body, p)) return false;
        }

        skip_ws(body, p);
        if (p < body.size() && body[p] == ',') { ++p; continue; }
        if (p < body.size() && body[p] == '}') { ++p; closed = true; break; }
        return false;
    }
    if (!closed) return false;
    skip_ws(body, p);
    return p == body.size();
}

inline bool send_all(ird_sock_t s, const void* buf, size_t len, int timeout_sec = 30) {
    using Clock = std::chrono::steady_clock;
    auto deadline = Clock::now() + std::chrono::seconds(timeout_sec);
    const char* p = reinterpret_cast<const char*>(buf);
#if !defined(_WIN32) && defined(MSG_NOSIGNAL)
    constexpr int send_flags = MSG_NOSIGNAL;
#else
    constexpr int send_flags = 0;
#endif
    while (len > 0) {
        if (g_stop_flag.load()) return false;
        auto now = Clock::now();
        if (now >= deadline) return false;
        auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        int wait_ms = (int)std::min<long long>(rem_ms, 200);
        int sel = ird_wait_sock(s, true, wait_ms);
        if (sel == 0) continue;
        if (sel < 0) return false;
        int n = (int)send(s, p, (int)std::min<size_t>(len, 65536), send_flags);
        if (n < 0) {
            if (ird_sock_would_block()) continue;
            return false;
        }
        if (n == 0) return false;
        p += n;
        len -= (size_t)n;
    }
    return true;
}

inline void send_response(ird_sock_t s, int code, const char* reason, const char* ctype, const void* body, size_t len, int timeout_sec = 30) {
    char hdr[512];
    int hn = std::snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        code, reason, ctype, len);
    if (hn <= 0) return;
    if (!send_all(s, hdr, (size_t)hn, timeout_sec)) return;
    if (len > 0) (void)send_all(s, body, len, timeout_sec);
}

inline void send_json(ird_sock_t s, int code, const char* reason, const std::string& json, int timeout_sec = 30) {
    send_response(s, code, reason, "application/json; charset=utf-8", json.data(), json.size(), timeout_sec);
}

inline std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

inline void set_sock_timeouts(ird_sock_t s, int recv_ms, int send_ms) {
#ifdef _WIN32
    DWORD r = (DWORD)recv_ms, w = (DWORD)send_ms;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&r), sizeof(r));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&w), sizeof(w));
#else
    timeval r{recv_ms / 1000, (recv_ms % 1000) * 1000};
    timeval w{send_ms / 1000, (send_ms % 1000) * 1000};
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &r, sizeof(r));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &w, sizeof(w));
#endif
}

inline int run_server(IrdEngine& engine, const std::string& host, int port, const std::string& model_name) {
    struct ServerScope {
        ird_sock_t srv = IRD_INVALID_SOCK;
#ifdef _WIN32
        bool wsa = false;
        bool ctrl = false;
#endif
        ~ServerScope() {
            if (srv != IRD_INVALID_SOCK) ird_close_sock(srv);
#ifdef _WIN32
            if (ctrl) SetConsoleCtrlHandler(ctrl_handler, FALSE);
            if (wsa) WSACleanup();
#endif
        }
    } scope;
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) throw std::runtime_error("WSAStartup failed");
    scope.wsa = true;
    if (SetConsoleCtrlHandler(ctrl_handler, TRUE)) scope.ctrl = true;
#endif
    scope.srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (scope.srv == IRD_INVALID_SOCK) throw std::runtime_error("socket() failed");
    ird_sock_t srv = scope.srv;
    int opt = 1;
#ifdef _WIN32
    setsockopt(srv, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        throw std::runtime_error("Invalid bind host: " + host);
    }
    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(srv, 16) != 0) {
        throw std::runtime_error("bind/listen failed on " + host + ":" + std::to_string(port));
    }
    if (!ird_set_nonblocking(srv)) {
        throw std::runtime_error("Failed to set listening socket non-blocking");
    }

    std::fprintf(stderr, "[rdna_irodori] HTTP server listening on http://%s:%d (model=%s, voices=%zu)\n",
                 host.c_str(), port, model_name.c_str(), engine.voices.size());
    std::fflush(stderr);

    std::atomic<uint32_t> seed_counter{1000};
    const std::string escaped_model = json_escape_str(model_name);
    constexpr int MAX_CONNS = 8;

    // Joinable worker pool (reaped on accept + guaranteed join-all on return/exception -> zero UAF / premature WSACleanup!)
    struct WorkerSlot {
        std::thread th;
        std::atomic<bool> done{false};
        ~WorkerSlot() { if (th.joinable()) th.join(); }
    };
    struct WorkerPoolGuard {
        std::vector<std::unique_ptr<WorkerSlot>> slots;
        void reap_finished() {
            for (auto it = slots.begin(); it != slots.end(); ) {
                if ((*it)->done.load(std::memory_order_acquire)) {
                    if ((*it)->th.joinable()) (*it)->th.join();
                    it = slots.erase(it);
                } else {
                    ++it;
                }
            }
        }
        void join_all() {
            for (auto& sl : slots) {
                if (sl && sl->th.joinable()) sl->th.join();
            }
            slots.clear();
        }
        ~WorkerPoolGuard() { join_all(); }
    } workers;
    workers.slots.reserve(MAX_CONNS);

    auto is_http_token_char = [](unsigned char c) -> bool {
        if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
        switch (c) {
            case '!': case '#': case '$': case '%': case '&': case '\'': case '*':
            case '+': case '-': case '.': case '^': case '_': case '`': case '|': case '~':
                return true;
            default:
                return false;
        }
    };

    auto handle_client = [&engine, &seed_counter, &escaped_model, is_http_token_char](ird_sock_t cli, std::atomic<bool>* done_flag) {
        struct ConnGuard {
            ird_sock_t s;
            std::atomic<bool>* done;
            ~ConnGuard() {
                ird_close_sock(s);
                if (done) done->store(true, std::memory_order_release);
            }
        } cg{cli, done_flag};

        int nodelay = 1;
        setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
        set_sock_timeouts(cli, 10000, 30000);

        // Separate 16 KiB header limit (+3 bytes delimiter lookahead) and 1 MiB body limit + linear incremental \r\n\r\n search
        constexpr size_t MAX_HDR_BYTES  = 16u * 1024u;
        constexpr size_t MAX_BODY_BYTES = 1u * 1024u * 1024u;
        std::string req_buf;
        req_buf.reserve(4096);
        char chunk[4096];
        size_t header_end = std::string::npos;
        size_t scan_pos = 0;
        size_t content_len = 0;
        bool bad_req = false;
        auto read_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (req_buf.size() <= MAX_HDR_BYTES + 4 + MAX_BODY_BYTES) {
            if (g_stop_flag.load()) { bad_req = true; break; }
            auto now = std::chrono::steady_clock::now();
            if (now >= read_deadline) { bad_req = true; break; }
            auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(read_deadline - now).count();
            int wait_ms = (int)std::min<long long>(rem_ms, 200);
            int csel = ird_wait_sock(cli, false, wait_ms);
            if (csel == 0) continue;
            if (csel < 0) break;
            int n = (int)recv(cli, chunk, sizeof(chunk), 0);
            if (n < 0) {
                if (ird_sock_would_block()) continue;
                break;
            }
            if (n == 0) break;
            req_buf.append(chunk, (size_t)n);
            if (header_end == std::string::npos) {
                size_t search_from = (scan_pos >= 3) ? (scan_pos - 3) : 0;
                header_end = req_buf.find("\r\n\r\n", search_from);
                scan_pos = req_buf.size();
                if (header_end == std::string::npos && req_buf.size() > MAX_HDR_BYTES + 3) {
                    bad_req = true;
                    break;
                }
                if (header_end != std::string::npos) {
                    if (header_end > MAX_HDR_BYTES) { bad_req = true; break; }
                    bool seen_cl = false;
                    size_t pos = req_buf.find("\r\n");
                    if (pos == std::string::npos || pos > header_end) { bad_req = true; break; }
                    pos += 2;
                    while (pos < header_end) {
                        size_t eol = req_buf.find("\r\n", pos);
                        if (eol == std::string::npos || eol > header_end) eol = header_end;
                        size_t colon = req_buf.find(':', pos);
                        if (colon == std::string::npos || colon >= eol || colon == pos) { bad_req = true; break; }
                        std::string hname = req_buf.substr(pos, colon - pos);
                        for (auto& c : hname) {
                            if (!is_http_token_char((unsigned char)c)) { bad_req = true; break; }
                            c = (char)std::tolower((unsigned char)c);
                        }
                        if (bad_req) break;
                        size_t vs = colon + 1;
                        while (vs < eol && (req_buf[vs] == ' ' || req_buf[vs] == '\t')) ++vs;
                        size_t ve = eol;
                        while (ve > vs && (req_buf[ve - 1] == ' ' || req_buf[ve - 1] == '\t')) --ve;
                        std::string hval = req_buf.substr(vs, ve - vs);
                        if (hname == "transfer-encoding") { bad_req = true; break; }
                        if (hname == "content-length") {
                            if (seen_cl || hval.empty()) { bad_req = true; break; }
                            for (char dc : hval) {
                                if (!std::isdigit((unsigned char)dc)) { bad_req = true; break; }
                            }
                            if (bad_req) break;
                            try { content_len = (size_t)std::stoull(hval); }
                            catch (...) { bad_req = true; break; }
                            seen_cl = true;
                        }
                        pos = (eol < header_end) ? (eol + 2) : header_end;
                    }
                    if (bad_req || content_len > MAX_BODY_BYTES) { bad_req = true; break; }
                }
            }
            if (header_end != std::string::npos && req_buf.size() >= header_end + 4 + content_len) break;
        }

        if (bad_req || header_end == std::string::npos || req_buf.size() < header_end + 4 + content_len) {
            send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"invalid_http_request\"}}");
            return;
        }

        size_t line_end = req_buf.find("\r\n");
        std::string req_line = req_buf.substr(0, line_end);
        std::string body = req_buf.substr(header_end + 4, content_len);

        // Exact METHOD + PATH parsing (strip ?query, no prefix-match confusion!)
        size_t sp1 = req_line.find(' ');
        size_t sp2 = (sp1 != std::string::npos) ? req_line.find(' ', sp1 + 1) : std::string::npos;
        if (sp1 == std::string::npos || sp2 == std::string::npos) {
            send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"malformed_request_line\"}}");
            return;
        }
        std::string method = req_line.substr(0, sp1);
        std::string raw_target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
        size_t qpos = raw_target.find('?');
        std::string path = (qpos == std::string::npos) ? raw_target : raw_target.substr(0, qpos);

        if (method == "GET" && (path == "/healthz" || path == "/health")) {
            const char* inst_env = std::getenv("IRODORI_INSTANCE_ID");
            std::string hjson = "{\"status\":\"ok\",\"engine\":\"rdna_irodori\",\"sample_rate\":48000,\"streaming_wav\":true,\"dynamic_lora_scale\":true,\"cpu_encoders\":";
            hjson += (engine.cpu_encoders_mode ? "true" : "false");
            char mb_buf[64];
            std::snprintf(mb_buf, sizeof(mb_buf), ",\"gpu_weights_mib\":%.1f,\"lora_loaded\":",
                          engine.gpu_weights_bytes() / (1024.0 * 1024.0));
            hjson += mb_buf;
            hjson += (engine.lora.loaded() ? "true" : "false");
            if (inst_env && inst_env[0] != '\0') {
                bool safe = true;
                for (const char* q = inst_env; *q; ++q) {
                    if (!std::isalnum((unsigned char)*q) && *q != '-' && *q != '_') { safe = false; break; }
                }
                if (safe) {
                    hjson += ",\"instance_id\":\"";
                    hjson += inst_env;
                    hjson += "\"";
                }
            }
            hjson += "}";
            send_json(cli, 200, "OK", hjson);
        } else if (method == "GET" && path == "/v1/models") {
            send_json(cli, 200, "OK", "{\"object\":\"list\",\"data\":[{\"id\":\"" + escaped_model + "\",\"object\":\"model\"}]}");
        } else if (method == "POST" && path == "/v1/audio/speech") {
            JsonReq jr;
            std::string fmt = "wav";
            if (!parse_speech_json(body, jr)) {
                send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"invalid_json\"}}");
            } else {
                fmt = jr.response_format;
                for (auto& ch : fmt) ch = (char)std::tolower((unsigned char)ch);
                if (fmt.empty()) fmt = "wav";
                if (fmt != "wav" && fmt != "pcm") {
                    send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"unsupported_response_format\"}}");
                } else if (jr.input.empty()) {
                    send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"empty_input\"}}");
                } else if (jr.input.size() > 4096) {
                    send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"input_too_long\"}}");
                } else if (jr.speed < 0.25f || jr.speed > 4.0f) {
                    send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"invalid_speed\"}}");
                } else if (jr.has_lora_scale && (!std::isfinite(jr.lora_scale) || jr.lora_scale < 0.0f || jr.lora_scale > 4.0f)) {
                    send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"invalid_lora_scale\"}}");
                } else {
                    const bool want_wav = (fmt == "wav");
                    try {
                        IrdSynthParams sp;
                        sp.text = jr.input;
                        sp.style_caption = !jr.style_caption.empty() ? jr.style_caption : jr.instructions;
                        sp.voice_caption = jr.voice_caption;
                        sp.num_steps = (jr.num_steps > 0) ? jr.num_steps : (engine.dit.is_meanflow ? 4 : 40);
                        sp.seed = jr.has_seed ? jr.seed : seed_counter.fetch_add(1);
                        sp.seconds = jr.seconds;
                        sp.duration_scale = (jr.duration_scale > 0.0f) ? jr.duration_scale : (1.0f / jr.speed);
                        if (jr.cfg_scale_text >= 0.0f)    sp.cfg_scale_text = jr.cfg_scale_text;
                        if (jr.cfg_scale_speaker >= 0.0f) sp.cfg_scale_speaker = jr.cfg_scale_speaker;
                        if (jr.cfg_scale_voice >= 0.0f)   sp.cfg_scale_voice = jr.cfg_scale_voice;
                        if (jr.cfg_scale_style >= 0.0f)   sp.cfg_scale_style = jr.cfg_scale_style;
                        if (jr.cfg_scale_tag >= 0.0f)     sp.cfg_scale_tag = jr.cfg_scale_tag;
                        if (jr.has_lora_scale)            sp.lora_scale = jr.lora_scale;
                        sp.trim_tail = jr.trim_tail;

                        IrdSynthTimings tm{};
                        bool headers_sent = false;
                        bool send_ok = true;
                        size_t total_body_bytes = 0;
                        size_t sent_bytes = 0;
                        std::string http_hdr;
                        uint8_t wav_hdr[44];
                        std::vector<int16_t> pcm16_aligned; // Properly aligned PCM16 buffer (fixes UB on odd HTTP header length!)
                        std::vector<uint8_t> chunk_wire;

                        try {
                            engine.synthesize_streaming(
                                sp, jr.voice, DacvaeRunner::FIRST_CHUNK_LAT,
                                [&](size_t total_samples, int sample_rate) {
                                    total_body_bytes = (want_wav ? 44u : 0u) + total_samples * 2u;
                                    char hdr[512];
                                    int hn = std::snprintf(hdr, sizeof(hdr),
                                        "HTTP/1.1 200 OK\r\n"
                                        "Content-Type: %s\r\n"
                                        "Content-Length: %zu\r\n"
                                        "Connection: close\r\n\r\n",
                                        want_wav ? "audio/wav" : "audio/pcm",
                                        total_body_bytes);
                                    http_hdr.assign(hdr, (size_t)hn);
                                    if (want_wav) ird_write_wav_header_pcm16(wav_hdr, total_samples, sample_rate);
                                },
                                [&](const float* pcm, size_t n_samp, int chunk_idx) -> bool {
                                    size_t pcm_bytes = n_samp * 2u;
                                    size_t hdr_payload = (chunk_idx == 0 && want_wav) ? 44u : 0u;
                                    if (sent_bytes + hdr_payload + pcm_bytes > total_body_bytes) {
                                        size_t rem = (total_body_bytes > sent_bytes + hdr_payload)
                                            ? (total_body_bytes - sent_bytes - hdr_payload) : 0u;
                                        pcm_bytes = rem & ~size_t(1u);
                                        n_samp = pcm_bytes / 2u;
                                    }
                                    pcm16_aligned.resize(n_samp);
                                    ird_float_to_pcm16(pcm, pcm16_aligned.data(), n_samp);
                                    if (chunk_idx == 0) {
                                        // Coalesce HTTP header + optional 44-byte WAV header + Chunk 0 PCM16 into ONE TCP flush!
                                        chunk_wire.resize(http_hdr.size() + hdr_payload + pcm_bytes);
                                        std::memcpy(chunk_wire.data(), http_hdr.data(), http_hdr.size());
                                        if (want_wav) std::memcpy(chunk_wire.data() + http_hdr.size(), wav_hdr, 44);
                                        if (pcm_bytes > 0) std::memcpy(chunk_wire.data() + http_hdr.size() + hdr_payload, pcm16_aligned.data(), pcm_bytes);
                                        headers_sent = true;
                                        send_ok = send_all(cli, chunk_wire.data(), chunk_wire.size());
                                        if (send_ok) sent_bytes += hdr_payload + pcm_bytes;
                                        return send_ok;
                                    }
                                    if (pcm_bytes == 0) return true;
                                    send_ok = send_all(cli, pcm16_aligned.data(), pcm_bytes);
                                    if (send_ok) sent_bytes += pcm_bytes;
                                    return send_ok;
                                },
                                &tm);
                            if (send_ok && headers_sent && sent_bytes != total_body_bytes) {
                                std::fprintf(stderr, "[HTTP WARN] streamed bytes mismatch: %zu != %zu\n", sent_bytes, total_body_bytes);
                            }
                            std::fprintf(stderr, "[HTTP 200] frames=%d/%d audio=%.2fs ttfa=%.1fms total=%.1fms (dit=%.1fms dec=%.1fms RTF=%.3f) bytes=%zu/%zu%s\n",
                                         tm.trimmed_frames, tm.frames, tm.audio_sec, tm.ttfa_ms, tm.total_ms, tm.dit_ms, tm.dec_ms,
                                         (tm.total_ms / 1000.0) / std::max(tm.audio_sec, 1e-6),
                                         sent_bytes, total_body_bytes, send_ok ? "" : " (client_aborted)");
                            std::fflush(stderr);
                        } catch (const std::exception& ex) {
                            std::fprintf(stderr, "[HTTP 500] synthesis error: %s\n", ex.what());
                            std::fflush(stderr);
                            if (!headers_sent) {
                                send_json(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"synthesis_failed\"}}");
                            }
                        }
                    } catch (const std::exception& ex) {
                        std::fprintf(stderr, "[HTTP 500] synthesis error: %s\n", ex.what());
                        send_json(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"synthesis_failed\"}}");
                    }
                }
            }
        } else {
            send_json(cli, 404, "Not Found", "{\"error\":{\"message\":\"not_found\"}}");
        }
    };

    while (!g_stop_flag.load()) {
        workers.reap_finished();
        int sel = ird_wait_sock(srv, false, 100);
        if (sel <= 0) continue;

        ird_sock_t cli = accept(srv, nullptr, nullptr);
        if (cli == IRD_INVALID_SOCK) continue;

        if (!ird_set_nonblocking(cli)) {
            ird_close_sock(cli);
            continue;
        }
        workers.reap_finished();
        if ((int)workers.slots.size() >= MAX_CONNS) {
            set_sock_timeouts(cli, 2000, 2000);
            send_json(cli, 503, "Service Unavailable", "{\"error\":{\"message\":\"server_busy\"}}", 2);
            ird_close_sock(cli);
            continue;
        }
        try {
            auto sl = std::make_unique<WorkerSlot>();
            std::atomic<bool>* done_ptr = &sl->done;
            workers.slots.push_back(std::move(sl));
            try {
                workers.slots.back()->th = std::thread(handle_client, cli, done_ptr);
            } catch (...) {
                workers.slots.pop_back();
                throw;
            }
        } catch (...) {
            ird_close_sock(cli);
        }
    }

    // Join ALL active worker threads cleanly BEFORE returning (WorkerPoolGuard also enforces on exception!)
    workers.join_all();
    return 0;
}

} // namespace ird_http
