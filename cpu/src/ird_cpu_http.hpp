#pragma once

// ============================================================================
// Non-Blocking OpenAI-Compatible HTTP Server for irodori_cpu.exe
//   - Concurrent joinable worker pool: GET /healthz & /health stay <1 ms during synthesis!
//   - Strict RFC 8259 JSON parser (handles escaped quotes, UTF-16 surrogate pairs, nested fields)
//   - Full OpenAI + rdna_irodori.exe field compatibility:
//       input / text, voice, instructions / style_caption / style, voice_caption,
//       response_format ("wav"|"pcm"), sample_rate (24000|48000), speed, duration_scale,
//       seconds, num_steps / steps, seed, trim_tail (+ graceful acceptance of cfg_scale_*, lora_scale)
//   - CORS preflight (OPTIONS), socket timeouts, graceful Ctrl+C / CTRL_CLOSE shutdown
// ============================================================================

#include "ird_cpu_tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <winsock2.h>
  #include <ws2tcpip.h>
  #pragma comment(lib, "ws2_32.lib")
  using ird_sock_t = SOCKET;
  static constexpr ird_sock_t IRD_INVALID_SOCK = INVALID_SOCKET;
  inline void ird_close_sock(ird_sock_t s) { if (s != INVALID_SOCKET) closesocket(s); }
#else
  #include <arpa/inet.h>
  #include <cerrno>
  #include <fcntl.h>
  #include <netinet/in.h>
  #include <netinet/tcp.h>
  #include <poll.h>
  #include <sys/socket.h>
  #include <unistd.h>
  using ird_sock_t = int;
  static constexpr ird_sock_t IRD_INVALID_SOCK = -1;
  inline void ird_close_sock(ird_sock_t s) { if (s >= 0) close(s); }
#endif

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

inline bool set_nonblocking(ird_sock_t s) {
#ifdef _WIN32
    u_long mode = 1;
    return ioctlsocket(s, FIONBIO, &mode) == 0;
#else
    int flags = fcntl(s, F_GETFL, 0);
    return flags >= 0 && fcntl(s, F_SETFL, flags | O_NONBLOCK) == 0;
#endif
}

inline bool sock_would_block() {
#ifdef _WIN32
    int e = WSAGetLastError();
    return e == WSAEWOULDBLOCK || e == WSAEINTR;
#else
    return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;
#endif
}

inline int wait_sock(ird_sock_t s, bool for_write, int wait_ms) {
#ifdef _WIN32
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(s, &fds);
    timeval tv{wait_ms / 1000, (wait_ms % 1000) * 1000};
    int r = select(0, for_write ? nullptr : &fds, for_write ? &fds : nullptr, nullptr, &tv);
    if (r < 0 && WSAGetLastError() == WSAEINTR) return 0;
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

inline bool is_valid_utf8(const std::string& s) {
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char b0 = (unsigned char)s[i];
        if (b0 < 0x80u) { ++i; continue; }
        if (b0 >= 0xC2u && b0 <= 0xDFu && i + 1 < n) {
            if (((unsigned char)s[i + 1] & 0xC0u) != 0x80u) return false;
            i += 2;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu && i + 2 < n) {
            unsigned char b1 = (unsigned char)s[i + 1], b2 = (unsigned char)s[i + 2];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            if ((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u)) return false;
            i += 3;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u && i + 3 < n) {
            unsigned char b1 = (unsigned char)s[i + 1], b2 = (unsigned char)s[i + 2], b3 = (unsigned char)s[i + 3];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            if ((b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 > 0x8Fu)) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

inline std::string json_escape(const std::string& s) {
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

struct SpeechRequest {
    std::string input;
    std::string voice;
    std::string style;
    std::string voice_caption;
    std::string decoder;        // "" => server default, or "fast24k" | "dacvae48k"
    std::string format = "wav";
    size_t max_caption_bytes = 0; // max byte length seen across all caption aliases
    int steps = 0;              // 0 => engine default (4)
    uint64_t seed = 0;
    bool has_seed = false;
    float speed = 1.0f;
    float duration_scale = 0.0f; // >0 overrides 1/speed
    float seconds = 0.0f;        // >0 forces frame count
    int sample_rate = 0;         // 0 => native rate of chosen decoder (24000 or 48000)
    bool trim_tail = true;
};

struct SpeechResponse {
    std::vector<uint8_t> body;
    std::string content_type = "audio/wav";
    std::string extra_headers;
    int status = 200;
    std::string error;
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
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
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
                        if      (h >= '0' && h <= '9') cp |= (uint32_t)(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (uint32_t)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (uint32_t)(h - 'A' + 10);
                        else return false;
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (p + 6 > s.size() || s[p] != '\\' || s[p + 1] != 'u') return false;
                        size_t lp = p + 2;
                        uint32_t lo = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s[lp++];
                            lo <<= 4;
                            if      (h >= '0' && h <= '9') lo |= (uint32_t)(h - '0');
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
    if (s[p] == '0') ++p;
    else if (s[p] >= '1' && s[p] <= '9') { while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p; }
    else return false;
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
        ++p; skip_ws(s, p);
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
        ++p; skip_ws(s, p);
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

inline bool parse_speech_json(const std::string& body, SpeechRequest& req) {
    if (!is_valid_utf8(body)) return false;
    size_t p = 0;
    skip_ws(body, p);
    if (p >= body.size() || body[p] != '{') return false;
    ++p;
    skip_ws(body, p);
    if (p < body.size() && body[p] == '}') {
        ++p; skip_ws(body, p);
        return p == body.size();
    }

    auto is_json_delim = [&](size_t idx) -> bool {
        if (idx >= body.size()) return true;
        char ch = body[idx];
        return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' ||
               ch == ',' || ch == '}' || ch == ']';
    };

    auto read_num = [&](double& val) -> bool {
        skip_ws(body, p);
        size_t st = p;
        if (!skip_json_number(body, p) || !is_json_delim(p)) return false;
        std::string tok = body.substr(st, p - st);
        errno = 0;
        char* endp = nullptr;
        val = std::strtod(tok.c_str(), &endp);
        return errno != ERANGE && endp == tok.c_str() + tok.size() && std::isfinite(val);
    };

    auto read_u64 = [&](uint64_t& val) -> bool {
        skip_ws(body, p);
        size_t st = p;
        if (p >= body.size() || !std::isdigit((unsigned char)body[p])) return false;
        if (body[p] == '0' && p + 1 < body.size() && std::isdigit((unsigned char)body[p + 1])) return false;
        while (p < body.size() && std::isdigit((unsigned char)body[p])) ++p;
        if (!is_json_delim(p)) return false;
        std::string tok = body.substr(st, p - st);
        errno = 0;
        char* endp = nullptr;
        unsigned long long u = std::strtoull(tok.c_str(), &endp, 10);
        if (errno == ERANGE || endp != tok.c_str() + tok.size()) return false;
        val = (uint64_t)u;
        return true;
    };

    std::string style_cap, instr_cap;
    req.max_caption_bytes = 0;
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
        } else if (key == "style_caption" || key == "style") {
            if (!parse_json_string(body, p, style_cap)) return false;
            req.max_caption_bytes = std::max(req.max_caption_bytes, style_cap.size());
        } else if (key == "instructions") {
            if (!parse_json_string(body, p, instr_cap)) return false;
            req.max_caption_bytes = std::max(req.max_caption_bytes, instr_cap.size());
        } else if (key == "voice_caption") {
            if (!parse_json_string(body, p, req.voice_caption)) return false;
            req.max_caption_bytes = std::max(req.max_caption_bytes, req.voice_caption.size());
        } else if (key == "decoder" || key == "codec") {
            if (!parse_json_string(body, p, req.decoder)) return false;
        } else if (key == "response_format") {
            if (!parse_json_string(body, p, req.format)) return false;
        } else if (key == "speed") {
            double v; if (!read_num(v) || v < 0.0 || v > 100.0) return false; req.speed = (float)v;
        } else if (key == "duration_scale") {
            double v; if (!read_num(v) || v < 0.0 || v > 10.0) return false; req.duration_scale = (float)v;
        } else if (key == "seconds") {
            double v; if (!read_num(v) || v < 0.0 || v > 120.0) return false; req.seconds = (float)v;
        } else if (key == "steps" || key == "num_steps") {
            uint64_t u = 0; if (!read_u64(u) || u > 64ull) return false; req.steps = (int)u;
        } else if (key == "seed") {
            uint64_t u = 0; if (!read_u64(u)) return false; req.seed = u; req.has_seed = true;
        } else if (key == "sample_rate") {
            uint64_t u = 0; if (!read_u64(u) || u > 384000ull) return false; req.sample_rate = (int)u;
        } else if (key == "trim_tail") {
            if (body.compare(p, 4, "true") == 0) { req.trim_tail = true; p += 4; }
            else if (body.compare(p, 5, "false") == 0) { req.trim_tail = false; p += 5; }
            else return false;
        } else {
            // Gracefully accept/ignore extra OpenAI or rdna_irodori fields (model, cfg_scale_*, lora_scale, etc.)
            if (!skip_json_val(body, p)) return false;
        }

        skip_ws(body, p);
        if (p < body.size() && body[p] == ',') { ++p; continue; }
        if (p < body.size() && body[p] == '}') { ++p; closed = true; break; }
        return false;
    }
    if (!closed) return false;
    skip_ws(body, p);
    if (p != body.size()) return false;
    req.style = !style_cap.empty() ? style_cap : instr_cap;
    return true;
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
        int sel = wait_sock(s, true, (int)std::min<long long>(rem_ms, 200));
        if (sel == 0) continue;
        if (sel < 0) return false;
        int n = (int)::send(s, p, (int)std::min<size_t>(len, 65536), send_flags);
        if (n < 0) { if (sock_would_block()) continue; return false; }
        if (n == 0) return false;
        p += n;
        len -= (size_t)n;
    }
    return true;
}

inline void send_http(ird_sock_t s, int code, const char* reason, const char* ctype,
                      const void* body, size_t len, int timeout_sec = 30, const std::string& extra_hdrs = "") {
    char hdr[1024];
    int hn = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %llu\r\n"
        "%s"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Connection: close\r\n\r\n",
        code, reason, ctype, (unsigned long long)len, extra_hdrs.c_str());
    if (hn <= 0) return;
    if (!send_all(s, hdr, (size_t)hn, timeout_sec)) return;
    if (len > 0) (void)send_all(s, body, len, timeout_sec);
}

inline void send_json(ird_sock_t s, int code, const char* reason, const std::string& json, int timeout_sec = 30) {
    send_http(s, code, reason, "application/json; charset=utf-8", json.data(), json.size(), timeout_sec);
}

inline int run_server(
        const std::string& host,
        int port,
        std::function<std::string()> get_health_json,
        std::function<SpeechResponse(const SpeechRequest&)> on_speech) {
    g_stop_flag.store(false);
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
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "[HTTP] WSAStartup failed\n");
        return 1;
    }
    scope.wsa = true;
    if (SetConsoleCtrlHandler(ctrl_handler, TRUE)) scope.ctrl = true;
#endif

    scope.srv = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (scope.srv == IRD_INVALID_SOCK) {
        std::fprintf(stderr, "[HTTP] socket() failed\n");
        return 1;
    }
    ird_sock_t srv = scope.srv;
    int yes = 1;
#ifdef _WIN32
    setsockopt(srv, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&yes), sizeof(yes));
#else
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "[HTTP] invalid bind host: %s\n", host.c_str());
        return 1;
    }
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(srv, 16) != 0) {
        std::fprintf(stderr, "[HTTP] bind/listen failed on %s:%d\n", host.c_str(), port);
        return 1;
    }
    if (!set_nonblocking(srv)) {
        std::fprintf(stderr, "[HTTP] failed to set non-blocking socket\n");
        return 1;
    }

    std::printf("[HTTP] Irodori-CPU API listening on http://%s:%d (non-blocking, 0 VRAM)\n", host.c_str(), port);
    std::fflush(stdout);

    constexpr int MAX_SYNTH_CONNS = 8;
    constexpr int MAX_TOTAL_CONNS = 32;
    std::atomic<int> active_synth{0};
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
                } else ++it;
            }
        }
        void join_all() {
            for (auto& sl : slots) if (sl && sl->th.joinable()) sl->th.join();
            slots.clear();
        }
        ~WorkerPoolGuard() { join_all(); }
    } workers;
    workers.slots.reserve(MAX_TOTAL_CONNS);

    auto handle_client = [&](ird_sock_t cli, std::atomic<bool>* done_flag) noexcept {
        struct ConnGuard {
            ird_sock_t s;
            std::atomic<bool>* done;
            ~ConnGuard() noexcept {
                ird_close_sock(s);
                if (done) done->store(true, std::memory_order_release);
            }
        } cg{cli, done_flag};

        try {
        int nodelay = 1;
        setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
        set_sock_timeouts(cli, 10000, 30000);

        constexpr size_t MAX_HDR_BYTES  = 16u * 1024u;
        constexpr size_t MAX_BODY_BYTES = 1u * 1024u * 1024u;
        std::string req_buf;
        req_buf.reserve(4096);
        char chunk[4096];
        size_t hdr_end = std::string::npos;
        size_t scan_pos = 0;
        size_t content_len = 0;
        bool bad_req = false;
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);

        while (req_buf.size() <= MAX_HDR_BYTES + 4 + MAX_BODY_BYTES) {
            if (g_stop_flag.load()) { bad_req = true; break; }
            auto now = std::chrono::steady_clock::now();
            if (now >= deadline) { bad_req = true; break; }
            auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            int sel = wait_sock(cli, false, (int)std::min<long long>(rem_ms, 200));
            if (sel == 0) continue;
            if (sel < 0) break;
            int n = (int)::recv(cli, chunk, sizeof(chunk), 0);
            if (n < 0) { if (sock_would_block()) continue; break; }
            if (n == 0) break;
            req_buf.append(chunk, (size_t)n);
            if (hdr_end == std::string::npos) {
                size_t sf = (scan_pos >= 3) ? (scan_pos - 3) : 0;
                hdr_end = req_buf.find("\r\n\r\n", sf);
                scan_pos = req_buf.size();
                if (hdr_end == std::string::npos && req_buf.size() > MAX_HDR_BYTES + 3) { bad_req = true; break; }
                if (hdr_end != std::string::npos) {
                    if (hdr_end > MAX_HDR_BYTES) { bad_req = true; break; }
                    std::string low = req_buf.substr(0, hdr_end);
                    for (char& ch : low) ch = (char)std::tolower((unsigned char)ch);
                    if (low.find("\r\ntransfer-encoding:") != std::string::npos) { bad_req = true; break; }
                    size_t clp = low.find("\r\ncontent-length:");
                    if (clp != std::string::npos) {
                        size_t vs = clp + 17;
                        while (vs < low.size() && (low[vs] == ' ' || low[vs] == '\t')) ++vs;
                        size_t ve = low.find("\r\n", vs);
                        if (ve == std::string::npos) ve = low.size();
                        while (ve > vs && (low[ve - 1] == ' ' || low[ve - 1] == '\t')) --ve;
                        std::string vstr = low.substr(vs, ve - vs);
                        if (vstr.empty()) { bad_req = true; break; }
                        for (char dc : vstr) if (!std::isdigit((unsigned char)dc)) { bad_req = true; break; }
                        if (bad_req) break;
                        try { content_len = (size_t)std::stoull(vstr); } catch (...) { bad_req = true; break; }
                    }
                    if (content_len > MAX_BODY_BYTES) { bad_req = true; break; }
                }
            }
            if (hdr_end != std::string::npos && req_buf.size() >= hdr_end + 4 + content_len) break;
        }

        if (bad_req || hdr_end == std::string::npos || req_buf.size() < hdr_end + 4 + content_len) {
            send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"invalid_http_request\"}}");
            return;
        }

        size_t line_end = req_buf.find("\r\n");
        std::string req_line = req_buf.substr(0, line_end);
        std::string body = req_buf.substr(hdr_end + 4, content_len);
        size_t sp1 = req_line.find(' ');
        size_t sp2 = (sp1 != std::string::npos) ? req_line.find(' ', sp1 + 1) : std::string::npos;
        if (sp1 == std::string::npos || sp2 == std::string::npos) {
            send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"malformed_request_line\"}}");
            return;
        }
        std::string method = req_line.substr(0, sp1);
        std::string target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
        size_t qpos = target.find('?');
        std::string path = (qpos == std::string::npos) ? target : target.substr(0, qpos);

        if (method == "OPTIONS") {
            send_http(cli, 204, "No Content", "text/plain", nullptr, 0);
        } else if (method == "GET" && (path == "/healthz" || path == "/health")) {
            std::string hj = get_health_json();
            send_json(cli, 200, "OK", hj);
        } else if (method == "GET" && path == "/v1/models") {
            send_json(cli, 200, "OK", "{\"object\":\"list\",\"data\":[{\"id\":\"irodori-v5-small-mf-cpu\",\"object\":\"model\"}]}");
        } else if (method == "POST" && path == "/v1/audio/speech") {
            // Acquire 1 of MAX_SYNTH_CONNS synthesis slots ONLY after light endpoints (/healthz, /v1/models, OPTIONS) bypass it!
            int cur_synth = active_synth.load(std::memory_order_acquire);
            bool acquired = false;
            while (cur_synth < MAX_SYNTH_CONNS) {
                if (active_synth.compare_exchange_weak(cur_synth, cur_synth + 1,
                                                       std::memory_order_acq_rel, std::memory_order_acquire)) {
                    acquired = true;
                    break;
                }
            }
            if (!acquired) {
                send_json(cli, 503, "Service Unavailable", "{\"error\":{\"message\":\"server_busy\"}}", 2);
                return;
            }
            struct SynthSlotGuard {
                std::atomic<int>& counter;
                ~SynthSlotGuard() noexcept { counter.fetch_sub(1, std::memory_order_release); }
            } ssg{active_synth};

            SpeechRequest sr;
            if (!parse_speech_json(body, sr)) {
                send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"invalid_json\"}}");
                return;
            }
            for (char& ch : sr.format) ch = (char)std::tolower((unsigned char)ch);
            if (sr.format.empty()) sr.format = "wav";
            if (sr.format != "wav" && sr.format != "pcm") {
                send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"unsupported_response_format\"}}");
                return;
            }
            if (sr.input.empty()) {
                send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"empty_input\"}}");
                return;
            }
            if (sr.input.size() > 4096) {
                send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"input_too_long\"}}");
                return;
            }
            constexpr size_t MAX_CAPTION_BYTES = 2048;
            if (sr.max_caption_bytes > MAX_CAPTION_BYTES ||
                sr.style.size() > MAX_CAPTION_BYTES ||
                sr.voice_caption.size() > MAX_CAPTION_BYTES) {
                send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"caption_too_long\"}}");
                return;
            }
            if (sr.voice.size() > 256) {
                send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"unknown_voice\"}}");
                return;
            }
            if (sr.decoder.size() > 64) {
                send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"invalid_request\"}}");
                return;
            }
            if (sr.speed < 0.25f || sr.speed > 4.0f) {
                send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"invalid_speed\"}}");
                return;
            }
            if (sr.sample_rate != 0 && sr.sample_rate != 24000 && sr.sample_rate != 48000) {
                send_json(cli, 400, "Bad Request", "{\"error\":{\"message\":\"unsupported_sample_rate\"}}");
                return;
            }
            auto resp = on_speech(sr);
            if (resp.status == 200) {
                send_http(cli, 200, "OK", resp.content_type.c_str(), resp.body.data(), resp.body.size(), 30, resp.extra_headers);
            } else {
                send_json(cli, resp.status, (resp.status == 400) ? "Bad Request" : "Error", "{\"error\":{\"message\":\"" + json_escape(resp.error) + "\"}}");
            }
        } else {
            send_json(cli, 404, "Not Found", "{\"error\":{\"message\":\"not_found\"}}");
        }
        } catch (const std::exception&) {
            try {
                static constexpr char ERR500[] = "{\"error\":{\"message\":\"internal_error\"}}";
                send_http(cli, 500, "Internal Server Error", "application/json", ERR500, sizeof(ERR500) - 1, 2);
            } catch (...) {}
        } catch (...) {
            try {
                static constexpr char ERR500[] = "{\"error\":{\"message\":\"internal_error\"}}";
                send_http(cli, 500, "Internal Server Error", "application/json", ERR500, sizeof(ERR500) - 1, 2);
            } catch (...) {}
        }
    };

    while (!g_stop_flag.load()) {
        workers.reap_finished();
        if (wait_sock(srv, false, 100) <= 0) continue;

        ird_sock_t cli = ::accept(srv, nullptr, nullptr);
        if (cli == IRD_INVALID_SOCK) continue;
        if (!set_nonblocking(cli)) { ird_close_sock(cli); continue; }

        workers.reap_finished();
        if ((int)workers.slots.size() >= MAX_TOTAL_CONNS) {
            set_sock_timeouts(cli, 2000, 2000);
            send_json(cli, 503, "Service Unavailable", "{\"error\":{\"message\":\"server_busy\"}}", 2);
            ird_close_sock(cli);
            continue;
        }
        try {
            auto sl = std::make_unique<WorkerSlot>();
            std::atomic<bool>* dp = &sl->done;
            workers.slots.push_back(std::move(sl));
            try {
                workers.slots.back()->th = std::thread(handle_client, cli, dp);
            } catch (...) {
                workers.slots.pop_back();
                throw;
            }
        } catch (...) {
            ird_close_sock(cli);
        }
    }

    workers.join_all();
    return 0;
}

} // namespace ird_http
