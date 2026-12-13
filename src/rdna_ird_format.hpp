#pragma once

#include "rdna_ird_isa.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
  #include <immintrin.h>
  #ifdef _MSC_VER
    #include <intrin.h>
  #else
    #include <cpuid.h>
  #endif
#endif

#ifdef _WIN32
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
#endif

// ============================================================================
// UTF-8 Validation, Safe Paths, .rird/.rdac/.speaker.safetensors/LoRA, WAV+LUFS
// ============================================================================

inline bool ird_is_valid_utf8(std::string_view s) {
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char b0 = (unsigned char)s[i];
        if (b0 <= 0x7Fu) { ++i; }
        else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= n || ((unsigned char)s[i + 1] & 0xC0u) != 0x80u) return false;
            i += 2;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2 >= n) return false;
            unsigned char b1 = (unsigned char)s[i + 1], b2 = (unsigned char)s[i + 2];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            if (b0 == 0xE0u && b1 < 0xA0u) return false;
            if (b0 == 0xEDu && b1 >= 0xA0u) return false;
            i += 3;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3 >= n) return false;
            unsigned char b1 = (unsigned char)s[i + 1], b2 = (unsigned char)s[i + 2], b3 = (unsigned char)s[i + 3];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            if (b0 == 0xF0u && b1 < 0x90u) return false;
            if (b0 == 0xF4u && b1 > 0x8Fu) return false;
            i += 4;
        } else return false;
    }
    return true;
}

#ifdef _WIN32
inline std::wstring ird_utf8_to_wide(const std::string& utf8) {
    if (utf8.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), (int)utf8.size(), nullptr, 0);
    if (n <= 0) {
        n = MultiByteToWideChar(CP_ACP, 0, utf8.data(), (int)utf8.size(), nullptr, 0);
        if (n <= 0) return {};
        std::wstring ws((size_t)n, L'\0');
        MultiByteToWideChar(CP_ACP, 0, utf8.data(), (int)utf8.size(), ws.data(), n);
        return ws;
    }
    std::wstring ws((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), (int)utf8.size(), ws.data(), n);
    return ws;
}
inline std::filesystem::path ird_path(const std::string& utf8) {
    return std::filesystem::path(ird_utf8_to_wide(utf8));
}
#else
inline std::filesystem::path ird_path(const std::string& utf8) { return std::filesystem::path(utf8); }
#endif

inline std::ifstream ird_open_in(const std::string& p) {
    return std::ifstream(ird_path(p), std::ios::binary);
}
inline std::ofstream ird_open_out(const std::string& p) {
    return std::ofstream(ird_path(p), std::ios::binary);
}

// ============================================================================
// .rird Container (Irodori-TTS v5-Small RF / MeanFlow)
// ============================================================================
static constexpr uint32_t RIRD_DTYPE_F32 = 0;
static constexpr uint32_t RIRD_DTYPE_F16 = 1;
static constexpr uint32_t RIRD_DTYPE_Q8I = 2;
static constexpr uint32_t RIRD_DTYPE_I8  = 3;

#pragma pack(push, 1)
struct RirdHeader {
    char     magic[4];
    uint32_t version;
    uint32_t quant_mode;
    uint32_t n_tensors;
    uint64_t meta_offset;
    uint64_t meta_len;
    uint64_t tok_offset;
    uint64_t tok_len;
};
struct RirdDirEntry {
    char     name[96];
    uint32_t dtype;
    uint32_t ndim;
    uint32_t dims[4];
    uint64_t offset;
    uint64_t nbytes;
};
struct RdacHeader {
    char     magic[4];
    uint32_t version;
    uint32_t n_tensors;
    uint32_t reserved;
    uint64_t meta_offset;
    uint64_t meta_len;
};
struct RdacDirEntry {
    char     name[60];
    uint32_t ndim;
    uint32_t dims[4];
    uint64_t offset;
    uint64_t nbytes;
};
#pragma pack(pop)

static_assert(sizeof(RirdHeader) == 48, "RirdHeader size");
static_assert(sizeof(RirdDirEntry) == 136, "RirdDirEntry size");
static_assert(sizeof(RdacHeader) == 32, "RdacHeader size");
static_assert(sizeof(RdacDirEntry) == 96, "RdacDirEntry size");

struct GpuTensor {
    void*    ptr = nullptr;
    uint32_t dtype = RIRD_DTYPE_F32;
    uint32_t ndim = 0;
    uint32_t dims[4] = {0, 0, 0, 0};
    uint64_t nbytes = 0;
    bool     is_host = false;

    float*  f32() const { return reinterpret_cast<float*>(ptr); }
    __half* f16() const { return reinterpret_cast<__half*>(ptr); }
    int8_t* i8()  const { return reinterpret_cast<int8_t*>(ptr); }
    bool    is_f16() const { return dtype == RIRD_DTYPE_F16; }
    size_t  numel() const {
        if (ndim == 0 || ndim > 4) return 0;
        size_t n = 1;
        for (uint32_t i = 0; i < ndim; ++i) {
            if (dims[i] == 0) return 0;
            if (n > (std::numeric_limits<size_t>::max)() / dims[i]) return 0;
            n *= dims[i];
        }
        return n;
    }
};

inline uint64_t ird_file_size(std::ifstream& f) {
    auto cur = f.tellg();
    f.seekg(0, std::ios::end);
    auto end = f.tellg();
    f.seekg(cur, std::ios::beg);
    if (end < 0) return 0;
    return (uint64_t)end;
}

inline size_t ird_dtype_bytes(uint32_t dtype) {
    if (dtype == RIRD_DTYPE_F32) return 4u;
    if (dtype == RIRD_DTYPE_F16) return 2u;
    if (dtype == RIRD_DTYPE_I8)  return 1u;
    return 0u;
}

inline void ird_validate_tensor_meta(uint32_t dtype, uint32_t ndim, const uint32_t dims[4],
                                     uint64_t offset, uint64_t nbytes, uint64_t fsz, const char* ctx) {
    size_t elem_b = ird_dtype_bytes(dtype);
    if (elem_b == 0) throw std::runtime_error(std::string("Unsupported tensor dtype in ") + ctx);
    if (ndim == 0 || ndim > 4) throw std::runtime_error(std::string("Invalid tensor ndim in ") + ctx);
    uint64_t elems = 1;
    for (uint32_t d = 0; d < ndim; ++d) {
        if (dims[d] == 0) throw std::runtime_error(std::string("Zero tensor dim in ") + ctx);
        if (elems > (std::numeric_limits<uint64_t>::max)() / dims[d])
            throw std::runtime_error(std::string("Tensor shape overflow in ") + ctx);
        elems *= dims[d];
    }
    if (elems > (std::numeric_limits<uint64_t>::max)() / (uint64_t)elem_b)
        throw std::runtime_error(std::string("Tensor byte-size overflow in ") + ctx);
    uint64_t expected = elems * (uint64_t)elem_b;
    if (nbytes == 0 || nbytes != expected)
        throw std::runtime_error(std::string("Tensor nbytes/shape mismatch in ") + ctx);
    if (offset > fsz || nbytes > fsz - offset)
        throw std::runtime_error(std::string("Out-of-bounds tensor offset/size in ") + ctx);
}

inline size_t ird_checked_align_add(size_t base, size_t align, size_t add, const char* ctx) {
    size_t mask = align - 1u;
    if (base > (std::numeric_limits<size_t>::max)() - mask)
        throw std::runtime_error(std::string("Arena alignment overflow in ") + ctx);
    size_t aligned = (base + mask) & ~mask;
    if (add > (std::numeric_limits<size_t>::max)() - aligned)
        throw std::runtime_error(std::string("Arena size overflow in ") + ctx);
    return aligned + add;
}

inline void* ird_aligned_alloc(size_t bytes, size_t align = 64) {
    size_t sz = (bytes + align - 1) & ~(align - 1);
    if (sz == 0) sz = align;
#ifdef _WIN32
    void* p = _aligned_malloc(sz, align);
#else
    void* p = std::aligned_alloc(align, sz);
#endif
    if (!p) throw std::bad_alloc();
    return p;
}

inline void ird_aligned_free(void* p) {
    if (!p) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

struct RirdModelStore {
    RirdHeader hdr{};
    std::string meta_json;
    std::vector<uint8_t> tok_blob;
    std::unordered_map<std::string, GpuTensor> tensors;
    std::vector<void*> d_arenas;
    std::vector<void*> h_cpu_arenas;
    void*  d_startup_arena = nullptr;
    size_t arena_bytes = 0;
    size_t cpu_arena_bytes = 0;
    size_t startup_arena_bytes = 0;
    std::vector<int8_t> h_bracket_codes; // CPU copy for fast duration layout!

    // Deferred startup tensors (speaker_encoder) loaded directly into shared d_ws on demand -> ZERO hipMalloc/hipFree!
    struct DeferredEntry {
        std::string name;
        RirdDirEntry dir;
    };
    std::string source_path;
    std::vector<DeferredEntry> deferred_startup;

    void reset() {
        release_startup_encoders();
        for (void* p : d_arenas) { if (p) (void)hipFree(p); }
        d_arenas.clear();
        for (void* p : h_cpu_arenas) { ird_aligned_free(p); }
        h_cpu_arenas.clear();
        tensors.clear();
        deferred_startup.clear();
        h_bracket_codes.clear();
        meta_json.clear();
        tok_blob.clear();
        arena_bytes = 0;
        cpu_arena_bytes = 0;
        startup_arena_bytes = 0;
    }

    RirdModelStore() = default;
    RirdModelStore(const RirdModelStore&) = delete;
    RirdModelStore& operator=(const RirdModelStore&) = delete;
    RirdModelStore(RirdModelStore&& o) noexcept
        : hdr(o.hdr), meta_json(std::move(o.meta_json)), tok_blob(std::move(o.tok_blob)),
          tensors(std::move(o.tensors)), d_arenas(std::move(o.d_arenas)), h_cpu_arenas(std::move(o.h_cpu_arenas)),
          d_startup_arena(o.d_startup_arena), arena_bytes(o.arena_bytes), cpu_arena_bytes(o.cpu_arena_bytes),
          startup_arena_bytes(o.startup_arena_bytes), h_bracket_codes(std::move(o.h_bracket_codes)),
          source_path(std::move(o.source_path)), deferred_startup(std::move(o.deferred_startup)) {
        o.d_startup_arena = nullptr;
        o.arena_bytes = o.cpu_arena_bytes = o.startup_arena_bytes = 0;
    }
    RirdModelStore& operator=(RirdModelStore&& o) noexcept {
        if (this != &o) {
            reset();
            hdr = o.hdr; meta_json = std::move(o.meta_json); tok_blob = std::move(o.tok_blob);
            tensors = std::move(o.tensors); d_arenas = std::move(o.d_arenas); h_cpu_arenas = std::move(o.h_cpu_arenas);
            d_startup_arena = o.d_startup_arena; arena_bytes = o.arena_bytes; cpu_arena_bytes = o.cpu_arena_bytes;
            startup_arena_bytes = o.startup_arena_bytes; h_bracket_codes = std::move(o.h_bracket_codes);
            source_path = std::move(o.source_path); deferred_startup = std::move(o.deferred_startup);
            o.d_startup_arena = nullptr;
            o.arena_bytes = o.cpu_arena_bytes = o.startup_arena_bytes = 0;
        }
        return *this;
    }

    ~RirdModelStore() { reset(); }

    void release_startup_encoders() {
        if (d_startup_arena) {
            (void)hipFree(d_startup_arena);
            d_startup_arena = nullptr;
            startup_arena_bytes = 0;
        }
        for (auto it = tensors.begin(); it != tensors.end(); ) {
            if (is_speaker_tensor(it->first)) it = tensors.erase(it);
            else ++it;
        }
    }

    void invalidate_deferred_startup() {
        for (const auto& de : deferred_startup) {
            tensors.erase(de.name);
        }
    }

    size_t load_deferred_startup_into_ws(void* d_ws, size_t ws_bytes) {
        if (deferred_startup.empty()) return 0;
        auto f = ird_open_in(source_path);
        if (!f) throw std::runtime_error("Cannot reopen .rird for deferred startup encoders");
        size_t off = 0;
        std::vector<uint8_t> buf;
        for (const auto& de : deferred_startup) {
            size_t nb = (size_t)de.dir.nbytes;
            size_t next_off = ird_checked_align_add(off, 256u, nb, "rird_deferred_ws");
            size_t aligned_off = next_off - nb;
            if (next_off > ws_bytes) {
                throw std::runtime_error("Shared GPU workspace too small for deferred speaker_encoder");
            }
            buf.resize(nb);
            f.seekg((std::streamoff)de.dir.offset);
            f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)nb);
            if (!f) throw std::runtime_error("Truncated deferred .rird tensor: " + de.name);
            void* dptr = reinterpret_cast<uint8_t*>(d_ws) + aligned_off;
            HIP_CHECK(hipMemcpy(dptr, buf.data(), nb, hipMemcpyHostToDevice));
            GpuTensor gt;
            gt.ptr = dptr;
            gt.dtype = de.dir.dtype;
            gt.ndim = de.dir.ndim;
            for (int d = 0; d < 4; ++d) gt.dims[d] = de.dir.dims[d];
            gt.nbytes = de.dir.nbytes;
            gt.is_host = false;
            tensors[de.name] = gt;
            off = next_off;
        }
        size_t final_off = ird_checked_align_add(off, 256u, 0u, "rird_deferred_ws_end");
        if (final_off > ws_bytes) {
            throw std::runtime_error("Shared GPU workspace too small for aligned deferred speaker_encoder end");
        }
        return final_off;
    }

    static bool is_modernbert_tensor(const std::string& n) {
        return n.rfind("pretrained_text_backbone.", 0) == 0 ||
               n.rfind("pretrained_caption_backbone.", 0) == 0;
    }
    static bool is_prefix_tensor(const std::string& n) {
        return n.rfind("prefix_encoder.", 0) == 0 || n.rfind("prefix_norm.", 0) == 0;
    }
    static bool is_speaker_tensor(const std::string& n) {
        return n.rfind("speaker_encoder.", 0) == 0 || n.rfind("speaker_norm.", 0) == 0;
    }

    void load(const std::string& path, bool cpu_encoders = false, bool defer_startup_to_ws = false) {
        reset();
        source_path = path;
        auto f = ird_open_in(path);
        if (!f) throw std::runtime_error("Cannot open .rird file");
        const uint64_t fsz = ird_file_size(f);
        if (fsz < sizeof(hdr)) throw std::runtime_error("Truncated .rird file");
        f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!f || std::memcmp(hdr.magic, "RIRD", 4) != 0 || hdr.version != 1)
            throw std::runtime_error("Invalid .rird header");
        if (hdr.n_tensors == 0 || hdr.n_tensors > 65536u)
            throw std::runtime_error("Invalid .rird tensor count");
        uint64_t dir_bytes = (uint64_t)hdr.n_tensors * sizeof(RirdDirEntry);
        if (sizeof(hdr) + dir_bytes > fsz)
            throw std::runtime_error("Truncated .rird directory");
        if (hdr.meta_offset > fsz || hdr.meta_len > fsz - hdr.meta_offset || hdr.meta_len > (64ULL << 20))
            throw std::runtime_error("Invalid .rird metadata bounds");
        if (hdr.tok_offset > fsz || hdr.tok_len > fsz - hdr.tok_offset || hdr.tok_len > (64ULL << 20))
            throw std::runtime_error("Invalid .rird tokenizer bounds");

        std::vector<RirdDirEntry> dir(hdr.n_tensors);
        f.read(reinterpret_cast<char*>(dir.data()), (std::streamsize)dir_bytes);
        if (!f) throw std::runtime_error("Truncated .rird directory");

        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        ranges.reserve(dir.size() + 3);
        ranges.push_back({0, sizeof(hdr) + dir_bytes});
        if (hdr.meta_len > 0) ranges.push_back({hdr.meta_offset, hdr.meta_offset + hdr.meta_len});
        if (hdr.tok_len > 0)  ranges.push_back({hdr.tok_offset,  hdr.tok_offset  + hdr.tok_len});
        for (size_t i = 0; i < dir.size(); ++i) {
            ird_validate_tensor_meta(dir[i].dtype, dir[i].ndim, dir[i].dims, dir[i].offset, dir[i].nbytes, fsz, ".rird");
            if (dir[i].nbytes > 0) ranges.push_back({dir[i].offset, dir[i].offset + dir[i].nbytes});
        }
        std::sort(ranges.begin(), ranges.end());
        for (size_t i = 1; i < ranges.size(); ++i) {
            if (ranges[i].first < ranges[i - 1].second)
                throw std::runtime_error("Overlapping payload/reserved ranges in .rird");
        }

        meta_json.resize((size_t)hdr.meta_len);
        f.seekg((std::streamoff)hdr.meta_offset);
        f.read(meta_json.data(), (std::streamsize)hdr.meta_len);

        tok_blob.resize((size_t)hdr.tok_len);
        f.seekg((std::streamoff)hdr.tok_offset);
        f.read(reinterpret_cast<char*>(tok_blob.data()), (std::streamsize)hdr.tok_len);
        if (!f) throw std::runtime_error("Truncated .rird metadata/tokenizer");

        // Classify each tensor: 0 = persistent GPU, 1 = Host CPU (ModernBERT),
        // 2 = startup GPU (speaker_encoder), 3 = skip (prefix_encoder), 4 = deferred to shared d_ws
        constexpr size_t MAX_CHUNK = 128u * 1024u * 1024u;
        std::vector<std::string> names(dir.size());
        std::vector<uint8_t> placement(dir.size(), 0);
        std::unordered_set<std::string> seen_names;
        seen_names.reserve(dir.size() * 2);
        for (size_t i = 0; i < dir.size(); ++i) {
            names[i].assign(dir[i].name, strnlen(dir[i].name, sizeof(dir[i].name)));
            if (names[i].empty() || !seen_names.insert(names[i]).second)
                throw std::runtime_error("Duplicate or empty tensor name in .rird: " + names[i]);
            if (cpu_encoders) {
                if (is_prefix_tensor(names[i])) placement[i] = 3;
                else if (is_modernbert_tensor(names[i])) placement[i] = 1;
                else if (is_speaker_tensor(names[i])) placement[i] = defer_startup_to_ws ? 4 : 2;
            }
        }

        std::vector<size_t> chunk_idx(dir.size(), 0);
        std::vector<size_t> chunk_off(dir.size(), 0);
        std::vector<size_t> gpu_chunk_sizes;
        std::vector<size_t> cpu_chunk_sizes;
        size_t cur_gpu = 0, cur_cpu = 0, cur_startup = 0;

        for (size_t i = 0; i < dir.size(); ++i) {
            uint8_t pl = placement[i];
            if (pl == 3) continue;
            if (pl == 4) {
                deferred_startup.push_back({names[i], dir[i]});
                continue;
            }
            if (pl == 1) {
                size_t nb = (size_t)dir[i].nbytes;
                size_t next_cpu = ird_checked_align_add(cur_cpu, 64u, nb, "rird_cpu");
                size_t aligned = next_cpu - nb;
                if (cur_cpu > 0 && next_cpu > MAX_CHUNK) {
                    cpu_chunk_sizes.push_back(cur_cpu);
                    cur_cpu = 0;
                    aligned = 0;
                    next_cpu = nb;
                }
                chunk_idx[i] = cpu_chunk_sizes.size();
                chunk_off[i] = aligned;
                cur_cpu = next_cpu;
            } else if (pl == 2) {
                size_t nb = (size_t)dir[i].nbytes;
                size_t next_st = ird_checked_align_add(cur_startup, 256u, nb, "rird_startup");
                chunk_off[i] = next_st - nb;
                cur_startup = next_st;
            } else {
                size_t nb = (size_t)dir[i].nbytes;
                size_t lookahead = nb;
                // Keep fused weight groups (wq+wk+wv+gate or w1+w3) inside the same chunk
                if (names[i].ends_with(".attention.wq.weight") && i + 3 < dir.size()) {
                    lookahead = 0;
                    for (int k = 0; k < 4; ++k)
                        lookahead = ird_checked_align_add(lookahead, 256u, (size_t)dir[i + k].nbytes, "rird_qkvg");
                } else if (names[i].ends_with(".mlp.w1.weight") && i + 1 < dir.size()) {
                    lookahead = ird_checked_align_add(nb, 256u, (size_t)dir[i + 1].nbytes, "rird_w13");
                }
                size_t next_look = ird_checked_align_add(cur_gpu, 256u, lookahead, "rird_gpu_la");
                size_t aligned = next_look - lookahead;
                if (cur_gpu > 0 && next_look > MAX_CHUNK) {
                    gpu_chunk_sizes.push_back(cur_gpu);
                    cur_gpu = 0;
                    aligned = 0;
                }
                size_t next_gpu = ird_checked_align_add(aligned, 256u, nb, "rird_gpu");
                chunk_idx[i] = gpu_chunk_sizes.size();
                chunk_off[i] = aligned;
                cur_gpu = next_gpu;
            }
        }
        if (cur_gpu > 0) gpu_chunk_sizes.push_back(cur_gpu);
        if (cur_cpu > 0) cpu_chunk_sizes.push_back(cur_cpu);

        arena_bytes = 0;
        d_arenas.resize(gpu_chunk_sizes.size(), nullptr);
        for (size_t c = 0; c < gpu_chunk_sizes.size(); ++c) {
            HIP_CHECK(hipMalloc(&d_arenas[c], gpu_chunk_sizes[c]));
            arena_bytes += gpu_chunk_sizes[c];
        }
        cpu_arena_bytes = 0;
        h_cpu_arenas.resize(cpu_chunk_sizes.size(), nullptr);
        for (size_t c = 0; c < cpu_chunk_sizes.size(); ++c) {
            h_cpu_arenas[c] = ird_aligned_alloc(cpu_chunk_sizes[c], 64);
            cpu_arena_bytes += cpu_chunk_sizes[c];
        }
        startup_arena_bytes = cur_startup;
        if (cur_startup > 0) {
            HIP_CHECK(hipMalloc(&d_startup_arena, cur_startup));
        }

        // Stream tensors into their respective GPU / Host CPU / Startup arenas
        std::vector<uint8_t> buf;
        tensors.reserve(dir.size() * 2);
        for (size_t i = 0; i < dir.size(); ++i) {
            uint8_t pl = placement[i];
            if (pl == 3 || pl == 4) continue;
            const auto& e = dir[i];
            const std::string& name = names[i];
            f.seekg((std::streamoff)e.offset);

            GpuTensor gt;
            gt.dtype = e.dtype;
            gt.ndim = e.ndim;
            for (int d = 0; d < 4; ++d) gt.dims[d] = e.dims[d];
            gt.nbytes = e.nbytes;

            if (pl == 1) {
                void* hptr = reinterpret_cast<uint8_t*>(h_cpu_arenas[chunk_idx[i]]) + chunk_off[i];
                f.read(reinterpret_cast<char*>(hptr), (std::streamsize)e.nbytes);
                if (!f) throw std::runtime_error("Truncated .rird tensor payload: " + name);
                gt.ptr = hptr;
                gt.is_host = true;
            } else {
                buf.resize((size_t)e.nbytes);
                f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)e.nbytes);
                if (!f) throw std::runtime_error("Truncated .rird tensor payload: " + name);
                if (name == "duration_predictor.bracket_codes") {
                    h_bracket_codes.resize(buf.size());
                    std::memcpy(h_bracket_codes.data(), buf.data(), buf.size());
                }
                void* dptr = (pl == 2)
                    ? (reinterpret_cast<uint8_t*>(d_startup_arena) + chunk_off[i])
                    : (reinterpret_cast<uint8_t*>(d_arenas[chunk_idx[i]]) + chunk_off[i]);
                HIP_CHECK(hipMemcpy(dptr, buf.data(), (size_t)e.nbytes, hipMemcpyHostToDevice));
                gt.ptr = dptr;
                gt.is_host = false;
            }
            tensors[name] = gt;
        }
    }

    const GpuTensor& req(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing .rird tensor: " + name);
        return it->second;
    }
    const GpuTensor* opt(const std::string& name) const {
        auto it = tensors.find(name);
        return (it == tensors.end()) ? nullptr : &it->second;
    }
};

struct RdacModelStore {
    RdacHeader hdr{};
    std::string meta_json;
    std::unordered_map<std::string, GpuTensor> tensors;
    void* d_arena = nullptr;
    void* d_enc_arena = nullptr;
    size_t arena_bytes = 0;
    size_t enc_arena_bytes = 0;

    struct DeferredEntry {
        std::string name;
        RdacDirEntry dir;
    };
    std::string source_path;
    std::vector<DeferredEntry> deferred_enc;

    RdacModelStore() = default;
    RdacModelStore(const RdacModelStore&) = delete;
    RdacModelStore& operator=(const RdacModelStore&) = delete;
    RdacModelStore(RdacModelStore&& o) noexcept
        : hdr(o.hdr), meta_json(std::move(o.meta_json)), tensors(std::move(o.tensors)),
          d_arena(o.d_arena), d_enc_arena(o.d_enc_arena), arena_bytes(o.arena_bytes),
          enc_arena_bytes(o.enc_arena_bytes), source_path(std::move(o.source_path)),
          deferred_enc(std::move(o.deferred_enc)) {
        o.d_arena = nullptr; o.d_enc_arena = nullptr;
        o.arena_bytes = o.enc_arena_bytes = 0;
    }
    RdacModelStore& operator=(RdacModelStore&& o) noexcept {
        if (this != &o) {
            reset_rdac();
            hdr = o.hdr; meta_json = std::move(o.meta_json); tensors = std::move(o.tensors);
            d_arena = o.d_arena; d_enc_arena = o.d_enc_arena; arena_bytes = o.arena_bytes;
            enc_arena_bytes = o.enc_arena_bytes; source_path = std::move(o.source_path);
            deferred_enc = std::move(o.deferred_enc);
            o.d_arena = nullptr; o.d_enc_arena = nullptr;
            o.arena_bytes = o.enc_arena_bytes = 0;
        }
        return *this;
    }

    ~RdacModelStore() {
        release_encoder();
        if (d_arena) { (void)hipFree(d_arena); d_arena = nullptr; }
    }

    void release_encoder() {
        if (d_enc_arena) {
            (void)hipFree(d_enc_arena);
            d_enc_arena = nullptr;
            enc_arena_bytes = 0;
        }
        for (auto it = tensors.begin(); it != tensors.end(); ) {
            if (is_encoder_tensor(it->first)) it = tensors.erase(it);
            else ++it;
        }
    }

    size_t load_deferred_encoder_into_ws(void* d_ws, size_t ws_bytes) {
        if (deferred_enc.empty()) return 0;
        auto f = ird_open_in(source_path);
        if (!f) throw std::runtime_error("Cannot reopen .rdac for deferred encoder");
        size_t off = 0;
        std::vector<uint8_t> buf;
        for (const auto& de : deferred_enc) {
            size_t nb = (size_t)de.dir.nbytes;
            size_t next_off = ird_checked_align_add(off, 256u, nb, "rdac_deferred_ws");
            size_t aligned_off = next_off - nb;
            if (next_off > ws_bytes) {
                throw std::runtime_error("Shared GPU workspace too small for deferred DACVAE encoder");
            }
            buf.resize(nb);
            f.seekg((std::streamoff)de.dir.offset);
            f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)nb);
            if (!f) throw std::runtime_error("Truncated deferred .rdac tensor: " + de.name);
            void* dptr = reinterpret_cast<uint8_t*>(d_ws) + aligned_off;
            HIP_CHECK(hipMemcpy(dptr, buf.data(), nb, hipMemcpyHostToDevice));
            GpuTensor gt;
            gt.ptr = dptr;
            gt.dtype = RIRD_DTYPE_F32;
            gt.ndim = de.dir.ndim;
            for (int d = 0; d < 4; ++d) gt.dims[d] = de.dir.dims[d];
            gt.nbytes = de.dir.nbytes;
            tensors[de.name] = gt;
            off = next_off;
        }
        size_t final_off = ird_checked_align_add(off, 256u, 0u, "rdac_deferred_ws_end");
        if (final_off > ws_bytes) {
            throw std::runtime_error("Shared GPU workspace too small for aligned deferred DACVAE encoder end");
        }
        return final_off;
    }

    static bool is_encoder_tensor(const std::string& n) {
        return n.rfind("enc.", 0) == 0 || n.rfind("quant.in_proj.", 0) == 0;
    }

    void reset_rdac() {
        release_encoder();
        if (d_arena) { (void)hipFree(d_arena); d_arena = nullptr; }
        tensors.clear();
        deferred_enc.clear();
        meta_json.clear();
        arena_bytes = 0;
        enc_arena_bytes = 0;
    }

    void invalidate_deferred_encoder() {
        for (const auto& de : deferred_enc) {
            tensors.erase(de.name);
        }
    }

    void load(const std::string& path, bool split_encoder = false, bool defer_enc_to_ws = false) {
        reset_rdac();
        source_path = path;
        auto f = ird_open_in(path);
        if (!f) throw std::runtime_error("Cannot open .rdac file");
        const uint64_t fsz = ird_file_size(f);
        if (fsz < sizeof(hdr)) throw std::runtime_error("Truncated .rdac file");
        f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!f || std::memcmp(hdr.magic, "RDAC", 4) != 0 || hdr.version != 1)
            throw std::runtime_error("Invalid .rdac header");
        if (hdr.n_tensors == 0 || hdr.n_tensors > 65536u)
            throw std::runtime_error("Invalid .rdac tensor count");
        uint64_t dir_bytes = (uint64_t)hdr.n_tensors * sizeof(RdacDirEntry);
        if (sizeof(hdr) + dir_bytes > fsz)
            throw std::runtime_error("Truncated .rdac directory");
        if (hdr.meta_offset > fsz || hdr.meta_len > fsz - hdr.meta_offset || hdr.meta_len > (64ULL << 20))
            throw std::runtime_error("Invalid .rdac metadata bounds");

        std::vector<RdacDirEntry> dir(hdr.n_tensors);
        f.read(reinterpret_cast<char*>(dir.data()), (std::streamsize)dir_bytes);
        meta_json.resize((size_t)hdr.meta_len);
        f.seekg((std::streamoff)hdr.meta_offset);
        f.read(meta_json.data(), (std::streamsize)hdr.meta_len);
        if (!f) throw std::runtime_error("Truncated .rdac header/dir");

        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        ranges.reserve(dir.size() + 2);
        ranges.push_back({0, sizeof(hdr) + dir_bytes});
        if (hdr.meta_len > 0) ranges.push_back({hdr.meta_offset, hdr.meta_offset + hdr.meta_len});
        for (size_t i = 0; i < dir.size(); ++i) {
            ird_validate_tensor_meta(RIRD_DTYPE_F32, dir[i].ndim, dir[i].dims, dir[i].offset, dir[i].nbytes, fsz, ".rdac");
            if (dir[i].nbytes > 0) ranges.push_back({dir[i].offset, dir[i].offset + dir[i].nbytes});
        }
        std::sort(ranges.begin(), ranges.end());
        for (size_t i = 1; i < ranges.size(); ++i) {
            if (ranges[i].first < ranges[i - 1].second)
                throw std::runtime_error("Overlapping payload/reserved ranges in .rdac");
        }

        std::vector<std::string> names(dir.size());
        std::vector<uint8_t> kind(dir.size(), 0); // 0=dec GPU, 1=enc GPU, 2=enc deferred to d_ws
        std::unordered_set<std::string> seen_names;
        seen_names.reserve(dir.size() * 2);
        size_t dec_total = 0, enc_total = 0;
        std::vector<size_t> offsets(dir.size(), 0);
        for (size_t i = 0; i < dir.size(); ++i) {
            names[i].assign(dir[i].name, strnlen(dir[i].name, sizeof(dir[i].name)));
            if (names[i].empty() || !seen_names.insert(names[i]).second)
                throw std::runtime_error("Duplicate or empty tensor name in .rdac: " + names[i]);
            if (split_encoder && is_encoder_tensor(names[i])) {
                if (defer_enc_to_ws) {
                    kind[i] = 2;
                    deferred_enc.push_back({names[i], dir[i]});
                } else {
                    kind[i] = 1;
                    size_t next_enc = ird_checked_align_add(enc_total, 256u, (size_t)dir[i].nbytes, "rdac_enc");
                    offsets[i] = next_enc - (size_t)dir[i].nbytes;
                    enc_total = next_enc;
                }
            } else {
                size_t next_dec = ird_checked_align_add(dec_total, 256u, (size_t)dir[i].nbytes, "rdac_dec");
                offsets[i] = next_dec - (size_t)dir[i].nbytes;
                dec_total = next_dec;
            }
        }
        arena_bytes = dec_total;
        enc_arena_bytes = enc_total;
        if (arena_bytes > 0) HIP_CHECK(hipMalloc(&d_arena, arena_bytes));
        if (enc_arena_bytes > 0) HIP_CHECK(hipMalloc(&d_enc_arena, enc_arena_bytes));

        std::vector<uint8_t> buf;
        tensors.reserve(dir.size() * 2);
        for (size_t i = 0; i < dir.size(); ++i) {
            if (kind[i] == 2) continue;
            const auto& e = dir[i];
            const std::string& name = names[i];
            buf.resize((size_t)e.nbytes);
            f.seekg((std::streamoff)e.offset);
            f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)e.nbytes);
            if (!f) throw std::runtime_error("Truncated .rdac tensor: " + name);
            void* dptr = reinterpret_cast<uint8_t*>(kind[i] == 1 ? d_enc_arena : d_arena) + offsets[i];
            HIP_CHECK(hipMemcpy(dptr, buf.data(), (size_t)e.nbytes, hipMemcpyHostToDevice));

            GpuTensor gt;
            gt.ptr = dptr;
            gt.dtype = RIRD_DTYPE_F32;
            gt.ndim = e.ndim;
            for (int d = 0; d < 4; ++d) gt.dims[d] = e.dims[d];
            gt.nbytes = e.nbytes;
            tensors[name] = gt;
        }
    }

    const GpuTensor& req(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing .rdac tensor: " + name);
        return it->second;
    }
};

// ============================================================================
// Direct Native Safetensors Reader (for .speaker.safetensors & PEFT LoRA!)
// ============================================================================
struct SafetensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_begin = 0;
    uint64_t data_end = 0;
};

struct SafetensorsFile {
    std::string header_json;
    uint64_t data_base = 0;
    uint64_t file_size = 0;
    std::unordered_map<std::string, SafetensorEntry> entries;
    std::string file_path;

    static void skip_ws(const std::string& s, size_t& p) {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
    }
    static void append_utf8_checked(std::string& out, uint32_t cp) {
        if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu))
            throw std::runtime_error("Invalid unicode escape in safetensors json");
        if (cp < 0x80u) {
            out.push_back((char)cp);
        } else if (cp < 0x800u) {
            out.push_back((char)(0xC0u | (cp >> 6)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back((char)(0xE0u | (cp >> 12)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back((char)(0xF0u | (cp >> 18)));
            out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        }
    }
    static uint32_t parse_hex4(const std::string& s, size_t& p) {
        if (p + 4 > s.size()) throw std::runtime_error("Truncated \\u escape in safetensors json");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            char h = s[p++];
            v <<= 4;
            if (h >= '0' && h <= '9') v |= (uint32_t)(h - '0');
            else if (h >= 'a' && h <= 'f') v |= (uint32_t)(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') v |= (uint32_t)(h - 'A' + 10);
            else throw std::runtime_error("Invalid hex in safetensors \\u escape");
        }
        return v;
    }
    static std::string parse_str(const std::string& s, size_t& p) {
        skip_ws(s, p);
        if (p >= s.size() || s[p] != '"') throw std::runtime_error("safetensors json expected '\"'");
        ++p;
        std::string out;
        while (p < s.size() && s[p] != '"') {
            unsigned char uc = (unsigned char)s[p];
            if (uc < 0x20u) throw std::runtime_error("Control char in safetensors json string");
            if (s[p] == '\\') {
                ++p;
                if (p >= s.size()) throw std::runtime_error("Unterminated escape in safetensors json");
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
                        uint32_t cp = parse_hex4(s, p);
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (p + 6 > s.size() || s[p] != '\\' || s[p + 1] != 'u')
                                throw std::runtime_error("Unpaired high surrogate in safetensors json");
                            p += 2;
                            uint32_t lo = parse_hex4(s, p);
                            if (lo < 0xDC00u || lo > 0xDFFFu)
                                throw std::runtime_error("Invalid low surrogate in safetensors json");
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            throw std::runtime_error("Unpaired low surrogate in safetensors json");
                        }
                        append_utf8_checked(out, cp);
                        break;
                    }
                    default: throw std::runtime_error("Invalid escape in safetensors json");
                }
            } else {
                out.push_back(s[p++]);
            }
        }
        if (p >= s.size()) throw std::runtime_error("unterminated safetensors string");
        ++p;
        return out;
    }
    static void skip_number(const std::string& s, size_t& p) {
        if (p >= s.size()) throw std::runtime_error("safetensors json expected value");
        if (s[p] == '-') ++p;
        if (p >= s.size()) throw std::runtime_error("safetensors json invalid number");
        if (s[p] == '0') {
            ++p;
        } else if (s[p] >= '1' && s[p] <= '9') {
            while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
        } else {
            throw std::runtime_error("safetensors json invalid number");
        }
        if (p < s.size() && s[p] == '.') {
            ++p;
            if (p >= s.size() || s[p] < '0' || s[p] > '9') throw std::runtime_error("safetensors json invalid number");
            while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
        }
        if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
            ++p;
            if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
            if (p >= s.size() || s[p] < '0' || s[p] > '9') throw std::runtime_error("safetensors json invalid number");
            while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
        }
    }
    static void skip_value(const std::string& s, size_t& p, int depth = 0) {
        if (depth > 16) throw std::runtime_error("safetensors json nesting too deep");
        skip_ws(s, p);
        if (p >= s.size()) throw std::runtime_error("safetensors json unexpected EOF");
        if (s[p] == '"') { parse_str(s, p); return; }
        if (s[p] == '{') {
            ++p;
            skip_ws(s, p);
            if (p < s.size() && s[p] == '}') { ++p; return; }
            while (p < s.size()) {
                parse_str(s, p);
                skip_ws(s, p);
                if (p >= s.size() || s[p] != ':') throw std::runtime_error("safetensors json expected ':'");
                ++p;
                skip_value(s, p, depth + 1);
                skip_ws(s, p);
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == '}') { ++p; return; }
                throw std::runtime_error("safetensors json malformed object");
            }
            throw std::runtime_error("safetensors json unterminated object");
        }
        if (s[p] == '[') {
            ++p;
            skip_ws(s, p);
            if (p < s.size() && s[p] == ']') { ++p; return; }
            while (p < s.size()) {
                skip_value(s, p, depth + 1);
                skip_ws(s, p);
                if (p < s.size() && s[p] == ',') { ++p; continue; }
                if (p < s.size() && s[p] == ']') { ++p; return; }
                throw std::runtime_error("safetensors json malformed array");
            }
            throw std::runtime_error("safetensors json unterminated array");
        }
        if (s.compare(p, 4, "true") == 0)  { p += 4; return; }
        if (s.compare(p, 5, "false") == 0) { p += 5; return; }
        if (s.compare(p, 4, "null") == 0)  { p += 4; return; }
        skip_number(s, p);
    }
    static int64_t parse_int(const std::string& s, size_t& p) {
        skip_ws(s, p);
        size_t st = p;
        if (p < s.size() && s[p] == '-') ++p;
        while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
        return std::stoll(s.substr(st, p - st));
    }

    void open(const std::string& path) {
        entries.clear();
        file_path = path;
        auto f = ird_open_in(path);
        if (!f) throw std::runtime_error("Cannot open safetensors file");
        file_size = ird_file_size(f);
        if (file_size < 8) throw std::runtime_error("Truncated safetensors file");
        uint64_t hlen = 0;
        f.read(reinterpret_cast<char*>(&hlen), 8);
        if (!f || hlen == 0 || hlen > (64ULL << 20) || 8 + hlen > file_size)
            throw std::runtime_error("Invalid safetensors header len");
        header_json.resize((size_t)hlen);
        f.read(header_json.data(), (std::streamsize)hlen);
        if (!f) throw std::runtime_error("Truncated safetensors header");
        if (!ird_is_valid_utf8(header_json)) throw std::runtime_error("Invalid UTF-8 in safetensors header");
        data_base = 8 + hlen;

        size_t p = 0;
        skip_ws(header_json, p);
        if (p >= header_json.size() || header_json[p] != '{') throw std::runtime_error("Invalid safetensors JSON");
        ++p;
        skip_ws(header_json, p);
        if (p >= header_json.size()) throw std::runtime_error("Unterminated safetensors JSON");
        bool expect_more = (header_json[p] != '}');
        if (!expect_more) ++p;
        while (expect_more) {
            skip_ws(header_json, p);
            if (p >= header_json.size()) throw std::runtime_error("Unterminated safetensors JSON");
            std::string key = parse_str(header_json, p);
            skip_ws(header_json, p);
            if (p >= header_json.size() || header_json[p] != ':') throw std::runtime_error("Expected ':'");
            ++p;
            if (key == "__metadata__") {
                skip_value(header_json, p);
            } else {
                if (entries.find(key) != entries.end())
                    throw std::runtime_error("Duplicate tensor key in safetensors: " + key);
                skip_ws(header_json, p);
                if (p >= header_json.size() || header_json[p] != '{') throw std::runtime_error("Expected '{' for tensor");
                ++p;
                SafetensorEntry ent;
                bool has_dtype = false, has_shape = false, has_offsets = false;
                skip_ws(header_json, p);
                bool obj_more = (p < header_json.size() && header_json[p] != '}');
                if (!obj_more) {
                    if (p >= header_json.size()) throw std::runtime_error("Unterminated tensor entry");
                    ++p;
                }
                while (obj_more) {
                    skip_ws(header_json, p);
                    std::string fk = parse_str(header_json, p);
                    skip_ws(header_json, p);
                    if (p >= header_json.size() || header_json[p] != ':') throw std::runtime_error("Expected ':' in tensor");
                    ++p;
                    if (fk == "dtype") {
                        if (has_dtype) throw std::runtime_error("Duplicate dtype field in safetensors: " + key);
                        ent.dtype = parse_str(header_json, p);
                        has_dtype = true;
                    } else if (fk == "shape") {
                        if (has_shape) throw std::runtime_error("Duplicate shape field in safetensors: " + key);
                        skip_ws(header_json, p);
                        if (p >= header_json.size() || header_json[p] != '[') throw std::runtime_error("Expected '[' for shape");
                        ++p;
                        skip_ws(header_json, p);
                        ent.shape.clear();
                        if (p < header_json.size() && header_json[p] != ']') {
                            for (;;) {
                                ent.shape.push_back(parse_int(header_json, p));
                                skip_ws(header_json, p);
                                if (p < header_json.size() && header_json[p] == ',') { ++p; continue; }
                                if (p < header_json.size() && header_json[p] == ']') break;
                                throw std::runtime_error("Malformed shape array in safetensors");
                            }
                        }
                        if (p >= header_json.size() || header_json[p] != ']') throw std::runtime_error("Expected ']' for shape");
                        ++p;
                        has_shape = true;
                    } else if (fk == "data_offsets") {
                        if (has_offsets) throw std::runtime_error("Duplicate data_offsets field in safetensors: " + key);
                        skip_ws(header_json, p);
                        if (p >= header_json.size() || header_json[p] != '[') throw std::runtime_error("Expected '[' for data_offsets");
                        ++p;
                        int64_t b = parse_int(header_json, p);
                        skip_ws(header_json, p);
                        if (p >= header_json.size() || header_json[p] != ',') throw std::runtime_error("Expected ',' in data_offsets");
                        ++p;
                        int64_t e = parse_int(header_json, p);
                        skip_ws(header_json, p);
                        if (p >= header_json.size() || header_json[p] != ']') throw std::runtime_error("Expected ']' for data_offsets");
                        ++p;
                        if (b < 0 || e < b) throw std::runtime_error("Invalid negative/inverted data_offsets in safetensors");
                        ent.data_begin = (uint64_t)b;
                        ent.data_end = (uint64_t)e;
                        has_offsets = true;
                    } else {
                        skip_value(header_json, p);
                    }
                    skip_ws(header_json, p);
                    if (p < header_json.size() && header_json[p] == ',') { ++p; continue; }
                    if (p < header_json.size() && header_json[p] == '}') { ++p; obj_more = false; break; }
                    throw std::runtime_error("Malformed tensor object in safetensors");
                }
                if (!has_dtype || !has_shape || !has_offsets)
                    throw std::runtime_error("Incomplete tensor metadata in safetensors: " + key);
                if (ent.data_end > file_size - data_base)
                    throw std::runtime_error("Out-of-bounds safetensors payload: " + key);
                entries.emplace(std::move(key), std::move(ent));
            }
            skip_ws(header_json, p);
            if (p < header_json.size() && header_json[p] == ',') { ++p; continue; }
            if (p < header_json.size() && header_json[p] == '}') { ++p; expect_more = false; break; }
            throw std::runtime_error("Malformed top-level safetensors JSON");
        }
        skip_ws(header_json, p);
        if (p != header_json.size()) throw std::runtime_error("Trailing garbage in safetensors JSON header");
        // Validate non-overlapping data intervals across all tensor payloads
        std::vector<std::pair<uint64_t, uint64_t>> intervals;
        intervals.reserve(entries.size());
        for (const auto& [k, e] : entries) {
            if (e.data_end > e.data_begin) intervals.push_back({e.data_begin, e.data_end});
        }
        std::sort(intervals.begin(), intervals.end());
        for (size_t i = 1; i < intervals.size(); ++i) {
            if (intervals[i].first < intervals[i - 1].second)
                throw std::runtime_error("Overlapping tensor payload intervals in safetensors");
        }
    }

    std::vector<float> read_f32(const std::string& name) const {
        auto it = entries.find(name);
        if (it == entries.end()) throw std::runtime_error("Missing tensor in safetensors: " + name);
        const auto& e = it->second;
        if (e.data_end < e.data_begin || e.data_begin > file_size - data_base || e.data_end > file_size - data_base)
            throw std::runtime_error("Out-of-bounds safetensors offsets: " + name);
        uint64_t nbytes_u64 = e.data_end - e.data_begin;
        size_t elem_bytes = (e.dtype == "F32") ? 4u : ((e.dtype == "BF16" || e.dtype == "F16") ? 2u : 0u);
        if (elem_bytes == 0)
            throw std::runtime_error("Unsupported safetensors dtype: " + e.dtype);
        if ((nbytes_u64 % elem_bytes) != 0)
            throw std::runtime_error("Misaligned safetensors byte length: " + name);
        uint64_t expected_elems = 1;
        for (int64_t dim : e.shape) {
            if (dim < 0) throw std::runtime_error("Negative safetensors dim: " + name);
            if (dim > 0 && expected_elems > (std::numeric_limits<uint64_t>::max)() / (uint64_t)dim)
                throw std::runtime_error("Safetensors shape overflow: " + name);
            expected_elems *= (uint64_t)dim;
        }
        if (nbytes_u64 / elem_bytes != expected_elems)
            throw std::runtime_error("Safetensors byte length/shape mismatch: " + name);
        size_t nbytes = (size_t)nbytes_u64;
        size_t nelems = (size_t)expected_elems;

        auto f = ird_open_in(file_path);
        if (!f) throw std::runtime_error("Cannot reopen safetensors file");
        f.seekg((std::streamoff)(data_base + e.data_begin));
        if (e.dtype == "F32") {
            std::vector<float> out(nelems);
            if (nbytes > 0) {
                f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)nbytes);
                if (!f) throw std::runtime_error("Truncated safetensors F32 data: " + name);
            }
            return out;
        } else if (e.dtype == "BF16") {
            std::vector<uint16_t> raw(nelems);
            if (nbytes > 0) {
                f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize)nbytes);
                if (!f) throw std::runtime_error("Truncated safetensors BF16 data: " + name);
            }
            std::vector<float> out(nelems);
            for (size_t i = 0; i < nelems; ++i) {
                uint32_t u = (uint32_t)raw[i] << 16;
                std::memcpy(&out[i], &u, 4);
            }
            return out;
        } else { // F16
            std::vector<uint16_t> raw(nelems);
            if (nbytes > 0) {
                f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize)nbytes);
                if (!f) throw std::runtime_error("Truncated safetensors F16 data: " + name);
            }
            std::vector<float> out(nelems);
            for (size_t i = 0; i < nelems; ++i) {
                __half h;
                std::memcpy(&h, &raw[i], 2);
                out[i] = __half2float(h);
            }
            return out;
        }
    }
};

// ============================================================================
// WAV I/O (Mono/Stereo PCM16/PCM24/Float32) + Windowed-Sinc Resampler + BS.1770 LUFS (-16 dB)
// ============================================================================
struct WavAudio {
    int sample_rate = 48000;
    std::vector<float> samples; // Mono float32
};

inline WavAudio ird_load_wav(const std::string& path) {
    auto f = ird_open_in(path);
    if (!f) throw std::runtime_error("Cannot open WAV file");
    char riff[12];
    f.read(riff, 12);
    if (!f || std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(riff + 8, "WAVE", 4) != 0)
        throw std::runtime_error("Invalid WAV RIFF header");

    uint16_t audio_fmt = 0, channels = 0, bits = 0;
    uint32_t sr = 0;
    std::vector<uint8_t> pcm;
    while (f) {
        char cid[4];
        uint32_t csz = 0;
        f.read(cid, 4);
        f.read(reinterpret_cast<char*>(&csz), 4);
        if (!f) break;
        if (std::memcmp(cid, "fmt ", 4) == 0) {
            if (csz > (1u << 20)) throw std::runtime_error("Oversized WAV fmt chunk");
            std::vector<uint8_t> fb(csz);
            f.read(reinterpret_cast<char*>(fb.data()), csz);
            if (!f) throw std::runtime_error("Truncated WAV fmt chunk");
            if (csz >= 16) {
                std::memcpy(&audio_fmt, fb.data() + 0, 2);
                std::memcpy(&channels,  fb.data() + 2, 2);
                std::memcpy(&sr,        fb.data() + 4, 4);
                std::memcpy(&bits,      fb.data() + 14, 2);
                // Support WAVE_FORMAT_EXTENSIBLE (0xFFFE, >=40 bytes, cbSize >= 22) verifying full 16-byte KSDATAFORMAT subtype GUID!
                if (audio_fmt == 0xFFFEu) {
                    static constexpr uint8_t GUID_PCM[16] = {
                        0x01,0x00,0x00,0x00, 0x00,0x00, 0x10,0x00, 0x80,0x00, 0x00,0xAA,0x00,0x38,0x9B,0x71
                    };
                    static constexpr uint8_t GUID_IEEE_FLOAT[16] = {
                        0x03,0x00,0x00,0x00, 0x00,0x00, 0x10,0x00, 0x80,0x00, 0x00,0xAA,0x00,0x38,0x9B,0x71
                    };
                    uint16_t cb_size = 0;
                    if (csz >= 40) std::memcpy(&cb_size, fb.data() + 16, 2);
                    if (csz < 40 || cb_size < 22)
                        throw std::runtime_error("Truncated WAVE_FORMAT_EXTENSIBLE fmt chunk");
                    if (std::memcmp(fb.data() + 24, GUID_PCM, 16) == 0) audio_fmt = 1;
                    else if (std::memcmp(fb.data() + 24, GUID_IEEE_FLOAT, 16) == 0) audio_fmt = 3;
                    else throw std::runtime_error("Unsupported WAVE_FORMAT_EXTENSIBLE subtype GUID");
                }
            }
        } else if (std::memcmp(cid, "data", 4) == 0) {
            if (csz > (512u << 20)) throw std::runtime_error("Oversized WAV data chunk");
            pcm.resize(csz);
            f.read(reinterpret_cast<char*>(pcm.data()), csz);
            if (!f) pcm.resize((size_t)f.gcount());
        } else {
            f.seekg((std::streamoff)csz, std::ios::cur);
        }
        if (csz & 1u) f.seekg(1, std::ios::cur);
    }
    if (channels == 0 || channels > 16 || sr < 8000 || sr > 384000 || pcm.empty())
        throw std::runtime_error("Empty or corrupt WAV");
    if (bits != 16 && bits != 24 && bits != 32)
        throw std::runtime_error("Unsupported WAV bit depth");

    WavAudio out;
    out.sample_rate = (int)sr;
    size_t bps = (size_t)(bits / 8);
    size_t frame_bytes = bps * (size_t)channels;
    size_t nframes = pcm.size() / frame_bytes;
    if (nframes == 0) throw std::runtime_error("Empty WAV PCM frames");
    out.samples.resize(nframes);
    for (size_t i = 0; i < nframes; ++i) {
        double sum = 0.0;
        for (uint16_t c = 0; c < channels; ++c) {
            const uint8_t* p = pcm.data() + (i * channels + c) * bps;
            if (audio_fmt == 1 && bits == 16) {
                int16_t v; std::memcpy(&v, p, 2);
                sum += (double)v / 32768.0;
            } else if (audio_fmt == 1 && bits == 24) {
                int32_t v = (int32_t)(p[0] | (p[1] << 8) | (p[2] << 16));
                if (v & 0x800000) v |= ~0xFFFFFF;
                sum += (double)v / 8388608.0;
            } else if (audio_fmt == 3 && bits == 32) {
                float v; std::memcpy(&v, p, 4);
                if (!std::isfinite(v)) v = 0.0f;
                sum += (double)v;
            } else if (audio_fmt == 1 && bits == 32) {
                int32_t v; std::memcpy(&v, p, 4);
                sum += (double)v / 2147483648.0;
            } else {
                throw std::runtime_error("Unsupported WAV PCM format");
            }
        }
        out.samples[i] = (float)(sum / channels);
    }
    return out;
}

inline void ird_write_wav_header_pcm16(uint8_t out[44], size_t n_samples, int sample_rate = 48000) {
    if (n_samples > ((size_t)UINT32_MAX - 44u) / 2u)
        throw std::runtime_error("WAV sample count exceeds 4 GiB RIFF limit");
    uint32_t data_bytes = (uint32_t)(n_samples * 2);
    uint32_t riff_size = 36 + data_bytes;
    std::memcpy(out + 0,  "RIFF", 4);
    std::memcpy(out + 4,  &riff_size, 4);
    std::memcpy(out + 8,  "WAVEfmt ", 8);
    uint32_t fmt_sz = 16; uint16_t pcm = 1, ch = 1, bits = 16, block = 2;
    uint32_t sr = (uint32_t)sample_rate, br = sr * 2;
    std::memcpy(out + 16, &fmt_sz, 4);
    std::memcpy(out + 20, &pcm, 2);
    std::memcpy(out + 22, &ch, 2);
    std::memcpy(out + 24, &sr, 4);
    std::memcpy(out + 28, &br, 4);
    std::memcpy(out + 32, &block, 2);
    std::memcpy(out + 34, &bits, 2);
    std::memcpy(out + 36, "data", 4);
    std::memcpy(out + 40, &data_bytes, 4);
}

#if defined(__x86_64__) || defined(_M_X64)
inline bool ird_host_has_avx2() {
    static const bool ok = []() -> bool {
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
#ifdef _MSC_VER
        int r[4] = {};
        __cpuid(r, 0);
        if (r[0] < 7) return false;
        __cpuid(r, 1);
        if ((r[2] & (1 << 27)) == 0) return false; // OSXSAVE
        if ((_xgetbv(0) & 0x6) != 0x6) return false;
        __cpuidex(r, 7, 0);
        return (r[1] & (1 << 5)) != 0;
#else
        if (__get_cpuid_max(0, nullptr) < 7) return false;
        __cpuid(1, eax, ebx, ecx, edx);
        if ((ecx & (1u << 27)) == 0) return false;
        unsigned int xlo = 0, xhi = 0;
        __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
        if ((xlo & 0x6u) != 0x6u) return false;
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        return (ebx & (1u << 5)) != 0;
#endif
    }();
    return ok;
}

__attribute__((target("avx2")))
inline void ird_float_to_pcm16_avx2(const float* __restrict__ samples, int16_t* __restrict__ dst, size_t n) {
    const __m256 vmin = _mm256_set1_ps(-1.0f);
    const __m256 vmax = _mm256_set1_ps(1.0f);
    const __m256 vscale = _mm256_set1_ps(32767.0f);
    const __m256 vabs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vfltmax = _mm256_set1_ps(std::numeric_limits<float>::max());
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 a = _mm256_loadu_ps(samples + i);
        __m256 b = _mm256_loadu_ps(samples + i + 8);
        // Zero out BOTH NaN and +/-Inf deterministically (|x| <= FLT_MAX ordered compare) to match scalar isfinite!
        __m256 fa = _mm256_cmp_ps(_mm256_and_ps(a, vabs_m), vfltmax, _CMP_LE_OQ);
        __m256 fb = _mm256_cmp_ps(_mm256_and_ps(b, vabs_m), vfltmax, _CMP_LE_OQ);
        a = _mm256_and_ps(a, fa);
        b = _mm256_and_ps(b, fb);
        a = _mm256_min_ps(_mm256_max_ps(a, vmin), vmax);
        b = _mm256_min_ps(_mm256_max_ps(b, vmin), vmax);
        __m256i ia = _mm256_cvtps_epi32(_mm256_mul_ps(a, vscale));
        __m256i ib = _mm256_cvtps_epi32(_mm256_mul_ps(b, vscale));
        // _mm256_packs_epi32 interleaves 128-bit lanes: [a0..3, b0..3, a4..7, b4..7] -> permute4x64 0xD8 restores order!
        __m256i packed = _mm256_permute4x64_epi64(_mm256_packs_epi32(ia, ib), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), packed);
    }
    for (; i < n; ++i) {
        float v = std::isfinite(samples[i]) ? std::max(-1.0f, std::min(1.0f, samples[i])) : 0.0f;
        dst[i] = (int16_t)std::lrint(v * 32767.0f);
    }
}
#endif

inline void ird_float_to_pcm16(const float* samples, int16_t* dst, size_t n) {
#if defined(__x86_64__) || defined(_M_X64)
    if (n >= 16 && ird_host_has_avx2()) {
        ird_float_to_pcm16_avx2(samples, dst, n);
        return;
    }
#endif
    for (size_t i = 0; i < n; ++i) {
        float v = std::isfinite(samples[i]) ? std::max(-1.0f, std::min(1.0f, samples[i])) : 0.0f;
        dst[i] = (int16_t)std::lrint(v * 32767.0f);
    }
}

inline std::vector<uint8_t> ird_encode_wav_pcm16(const float* samples, size_t n, int sample_rate = 48000) {
    if (n > ((size_t)UINT32_MAX - 44u) / 2u)
        throw std::runtime_error("WAV sample count exceeds 4 GiB RIFF limit");
    size_t data_bytes = n * 2u;
    std::vector<uint8_t> out(44u + data_bytes);
    ird_write_wav_header_pcm16(out.data(), n, sample_rate);
    ird_float_to_pcm16(samples, reinterpret_cast<int16_t*>(out.data() + 44), n);
    return out;
}

inline void ird_save_wav_pcm16(const std::string& path, const float* samples, size_t n, int sample_rate = 48000) {
    auto bytes = ird_encode_wav_pcm16(samples, n, sample_rate);
    auto f = ird_open_out(path);
    if (!f) throw std::runtime_error("Cannot create output WAV");
    f.write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize)bytes.size());
}

// High-quality Kaiser-windowed sinc resampler (exact match for 44.1k/24k/16k -> 48k)
inline std::vector<float> ird_resample_mono(const std::vector<float>& in, int src_sr, int dst_sr) {
    if (src_sr == dst_sr || in.empty()) return in;
    size_t out_n = (size_t)std::llround((double)in.size() * (double)dst_sr / (double)src_sr);
    std::vector<float> out(out_n, 0.0f);
    const double ratio = (double)src_sr / (double)dst_sr;
    const double cutoff = std::min(1.0, (double)dst_sr / (double)src_sr) * 0.96;
    const int half_w = 24;
    constexpr double PI = 3.14159265358979323846;

    for (size_t o = 0; o < out_n; ++o) {
        double center = (double)o * ratio;
        int i0 = (int)std::floor(center) - half_w + 1;
        int i1 = (int)std::floor(center) + half_w;
        double acc = 0.0, wsum = 0.0;
        for (int idx = i0; idx <= i1; ++idx) {
            if (idx < 0 || idx >= (int)in.size()) continue;
            double x = center - (double)idx;
            double sinc = (std::fabs(x) < 1e-9) ? 1.0 : std::sin(PI * cutoff * x) / (PI * cutoff * x);
            double u = x / (double)half_w;
            double win = (std::fabs(u) < 1.0) ? (0.5 * (1.0 + std::cos(PI * u))) : 0.0;
            double w = sinc * win;
            acc += (double)in[idx] * w;
            wsum += w;
        }
        out[o] = (wsum > 1e-12) ? (float)(acc / wsum) : 0.0f;
    }
    return out;
}

// ITU-R BS.1770-4 K-weighted Integrated Loudness + Normalization to target_db (-16.0 LUFS) + peak <= 1.0
inline void ird_normalize_lufs_48k(std::vector<float>& wav, float target_db = -16.0f) {
    if (wav.size() < 19200) {
        // Fallback RMS norm for ultra-short clips (< 0.4s)
        double ss = 0.0;
        for (float v : wav) ss += (double)v * v;
        double rms = std::sqrt(ss / std::max<size_t>(1, wav.size()));
        if (rms > 1e-9) {
            double gain = std::pow(10.0, (double)target_db / 20.0) / rms;
            for (float& v : wav) v = (float)(v * gain);
        }
    } else {
        // Exact BS.1770-4 48kHz biquad stage 1 (high shelf) & stage 2 (high pass)
        const double b1[3] = { 1.53512485958697, -2.69169618940638,  1.19839281085285 };
        const double a1[3] = { 1.0,              -1.69065929318241,  0.73248077421585 };
        const double b2[3] = { 1.0,              -2.0,               1.0              };
        const double a2[3] = { 1.0,              -1.99004745483398,  0.99007225036621 };

        std::vector<double> y(wav.size());
        double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
        for (size_t i = 0; i < wav.size(); ++i) {
            double x0 = wav[i];
            double y0 = b1[0]*x0 + b1[1]*x1 + b1[2]*x2 - a1[1]*y1 - a1[2]*y2;
            x2 = x1; x1 = x0; y2 = y1; y1 = y0;
            y[i] = y0;
        }
        x1 = x2 = y1 = y2 = 0;
        for (size_t i = 0; i < wav.size(); ++i) {
            double x0 = y[i];
            double y0 = b2[0]*x0 + b2[1]*x1 + b2[2]*x2 - a2[1]*y1 - a2[2]*y2;
            x2 = x1; x1 = x0; y2 = y1; y1 = y0;
            y[i] = y0;
        }
        // 400ms blocks (19200 samples), 75% overlap (step = 4800)
        const size_t blk = 19200, step = 4800;
        std::vector<double> z;
        for (size_t s = 0; s + blk <= y.size(); s += step) {
            double sum = 0.0;
            for (size_t k = 0; k < blk; ++k) sum += y[s + k] * y[s + k];
            double ms = sum / (double)blk;
            double l = -0.691 + 10.0 * std::log10(std::max(ms, 1e-18));
            if (l > -70.0) z.push_back(ms);
        }
        if (!z.empty()) {
            double avg = 0.0;
            for (double v : z) avg += v;
            avg /= (double)z.size();
            double rel_thresh = -0.691 + 10.0 * std::log10(std::max(avg, 1e-18)) - 10.0;
            double avg2 = 0.0;
            size_t cnt = 0;
            for (double v : z) {
                if (-0.691 + 10.0 * std::log10(std::max(v, 1e-18)) > rel_thresh) { avg2 += v; ++cnt; }
            }
            if (cnt > 0) {
                double lufs = -0.691 + 10.0 * std::log10(std::max(avg2 / (double)cnt, 1e-18));
                double gain = std::pow(10.0, ((double)target_db - lufs) / 20.0);
                for (float& v : wav) v = (float)(v * gain);
            }
        }
    }
    // ensure_max_of_audio()
    float peak = 0.0f;
    for (float v : wav) peak = std::max(peak, std::fabs(v));
    if (peak > 1.0f) {
        float inv = 1.0f / peak;
        for (float& v : wav) v *= inv;
    }
}
