#pragma once

// ============================================================================
// Zero-Copy Read-Only Memory-Mapped Loader for .icpu & .ilfm + WAV/LUFS I/O
//   - Win32 CreateFileMappingW / MapViewOfFile guarantees 64 KB base alignment
//     -> every 64-byte aligned tensor in .icpu/.ilfm is directly AVX-512 aligned!
//   - Unused branches (e.g., caption ModernBERT ~600 MiB, prefix encoder ~100 MiB)
//     are NEVER faulted into physical RAM!
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
#else
  #include <fcntl.h>
  #include <sys/mman.h>
  #include <sys/stat.h>
  #include <unistd.h>
#endif

namespace ird_cpu {

// ============================================================================
// UTF-8 Safe Cross-Platform Path & File Helpers (Fixes Chinese/Japanese paths on Windows!)
// ============================================================================
#ifdef _WIN32
inline std::string wide_to_utf8(const wchar_t* ws) {
    if (!ws || ws[0] == L'\0') return {};
    int ulen = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (ulen <= 1) return {};
    std::string s((size_t)ulen, '\0');
    int written = WideCharToMultiByte(CP_UTF8, 0, ws, -1, s.data(), ulen, nullptr, nullptr);
    if (written <= 0) {
        throw std::runtime_error("WideCharToMultiByte UTF-8 conversion failed");
    }
    s.resize((size_t)written);
    if (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}
#endif

inline std::filesystem::path utf8_to_fs_path(const std::string& utf8) {
#ifdef _WIN32
    if (utf8.empty()) return {};
    int wlen = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), (int)utf8.size(), nullptr, 0);
    if (wlen <= 0) return std::filesystem::path(utf8);
    std::wstring ws((size_t)wlen, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), (int)utf8.size(), ws.data(), wlen);
    return std::filesystem::path(std::move(ws));
#else
    return std::filesystem::path(utf8);
#endif
}

inline std::string read_text_utf8_nobom(const std::string& path) {
    std::ifstream f(utf8_to_fs_path(path), std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open text file: " + path);
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (s.size() >= 3 && (unsigned char)s[0] == 0xEFu && (unsigned char)s[1] == 0xBBu && (unsigned char)s[2] == 0xBFu) {
        s.erase(0, 3);
    }
    return s;
}

enum TensorDtype : uint32_t {
    DTYPE_F32         = 0,
    DTYPE_BF16_RAW    = 1,
    DTYPE_BF16_PACK   = 2,
    DTYPE_I8_PACK     = 3,
    DTYPE_I8_RAW      = 4,
    DTYPE_F32_PACK    = 5,
    DTYPE_I8_G80_PACK = 6,
};

enum TensorDtypeMask : uint32_t {
    DMASK_F32         = 1u << DTYPE_F32,
    DMASK_BF16_RAW    = 1u << DTYPE_BF16_RAW,
    DMASK_BF16_PACK   = 1u << DTYPE_BF16_PACK,
    DMASK_I8_PACK     = 1u << DTYPE_I8_PACK,
    DMASK_I8_RAW      = 1u << DTYPE_I8_RAW,
    DMASK_F32_PACK    = 1u << DTYPE_F32_PACK,
    DMASK_I8_G80_PACK = 1u << DTYPE_I8_G80_PACK,
    DMASK_LINEAR_ANY  = DMASK_F32 | DMASK_F32_PACK | DMASK_BF16_PACK | DMASK_I8_PACK | DMASK_I8_G80_PACK,
    DMASK_LINEAR_F32  = DMASK_F32 | DMASK_F32_PACK,
    DMASK_EMB_ANY     = DMASK_F32 | DMASK_BF16_RAW,
};

struct CpuTensor {
    std::string name;
    TensorDtype dtype = DTYPE_F32;
    uint32_t ndim = 0;
    uint32_t dims[4] = {0, 0, 0, 0};
    const uint8_t* data = nullptr;
    uint64_t nbytes = 0;

    const float*    f32()    const { return reinterpret_cast<const float*>(data); }
    const uint16_t* bf16()   const { return reinterpret_cast<const uint16_t*>(data); }
    const int8_t*   i8()     const { return reinterpret_cast<const int8_t*>(data); }

    int rows() const { return (int)dims[0]; }
    int cols() const { return (ndim >= 2) ? (int)dims[1] : 1; }

    // For DTYPE_I8_PACK: layout = [packed_i8] (64B aligned) + [scale F32 * N_pad] (64B aligned) + [rowsum I32 * N_pad]
    static size_t align64(size_t x) { return (x + 63u) & ~size_t(63u); }
    const float* i8_scales() const {
        size_t N_pad = (dims[0] + 15u) & ~size_t(15u);
        size_t K_pad = (dims[1] + 3u)  & ~size_t(3u);
        size_t off = align64(N_pad * K_pad);
        return reinterpret_cast<const float*>(data + off);
    }
    const int32_t* i8_rowsums() const {
        size_t N_pad = (dims[0] + 15u) & ~size_t(15u);
        size_t K_pad = (dims[1] + 3u)  & ~size_t(3u);
        size_t off = align64(align64(N_pad * K_pad) + N_pad * sizeof(float));
        return reinterpret_cast<const int32_t*>(data + off);
    }

    // For DTYPE_I8_G80_PACK (G=80, 20 quads/group):
    //   [packed_i8: N_pad * K_pad] (64B aligned)
    //   + [scales F32: (N_pad/16) * n_groups * 16] (64B aligned)
    //   + [rowsums I32: (N_pad/16) * n_groups * 16]
    int i8_g80_ngroups() const { return (int)((dims[1] + 79u) / 80u); }
    const float* i8_g80_scales() const {
        size_t N_pad = (dims[0] + 15u) & ~size_t(15u);
        size_t K_pad = (size_t)i8_g80_ngroups() * 80u;
        size_t off = align64(N_pad * K_pad);
        return reinterpret_cast<const float*>(data + off);
    }
    const int32_t* i8_g80_rowsums() const {
        size_t N_pad = (dims[0] + 15u) & ~size_t(15u);
        size_t ng = (size_t)i8_g80_ngroups();
        size_t K_pad = ng * 80u;
        size_t off = align64(align64(N_pad * K_pad) + N_pad * ng * sizeof(float));
        return reinterpret_cast<const int32_t*>(data + off);
    }
};

class MmapFile {
public:
    MmapFile() = default;
    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;
    ~MmapFile() { close(); }

    void open(const std::string& path) {
        close();
#ifdef _WIN32
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), (int)path.size(), nullptr, 0);
        if (wlen <= 0) {
            throw std::runtime_error("Invalid UTF-8 file path");
        }
        std::wstring wp((size_t)wlen, L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), (int)path.size(), wp.data(), wlen);

        h_file_ = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h_file_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("Cannot open file: " + path);
        }
        if (GetFileType(h_file_) != FILE_TYPE_DISK) {
            close();
            throw std::runtime_error("Non-regular file not supported for mmap: " + path);
        }
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(h_file_, &fsz) || fsz.QuadPart <= 0) {
            close();
            throw std::runtime_error("Empty or invalid file size: " + path);
        }
        size_ = (uint64_t)fsz.QuadPart;
        h_map_ = CreateFileMappingW(h_file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!h_map_) {
            close();
            throw std::runtime_error("CreateFileMappingW failed: " + path);
        }
        view_ = static_cast<const uint8_t*>(MapViewOfFile(h_map_, FILE_MAP_READ, 0, 0, 0));
        if (!view_) {
            close();
            throw std::runtime_error("MapViewOfFile failed: " + path);
        }
#else
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("Cannot open file: " + path);
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            ::close(fd);
            throw std::runtime_error("Empty, non-regular, or invalid file size: " + path);
        }
        if ((uint64_t)st.st_size > (uint64_t)std::numeric_limits<size_t>::max()) {
            ::close(fd);
            throw std::runtime_error("File too large to mmap: " + path);
        }
        size_t fsz = (size_t)st.st_size;
        void* p = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) {
            throw std::runtime_error("mmap failed: " + path);
        }
        view_ = static_cast<const uint8_t*>(p);
        size_ = (uint64_t)fsz;
#endif
    }

    void close() {
#ifdef _WIN32
        if (view_) { UnmapViewOfFile(view_); view_ = nullptr; }
        if (h_map_) { CloseHandle(h_map_); h_map_ = nullptr; }
        if (h_file_ != INVALID_HANDLE_VALUE) { CloseHandle(h_file_); h_file_ = INVALID_HANDLE_VALUE; }
#else
        if (view_) {
            ::munmap(const_cast<uint8_t*>(view_), (size_t)size_);
            view_ = nullptr;
        }
#endif
        size_ = 0;
    }

    const uint8_t* data() const { return view_; }
    uint64_t size() const { return size_; }

private:
#ifdef _WIN32
    HANDLE h_file_ = INVALID_HANDLE_VALUE;
    HANDLE h_map_  = nullptr;
#endif
    const uint8_t* view_ = nullptr;
    uint64_t size_ = 0;
};

#pragma pack(push, 1)
struct IcpuHeader {
    char     magic[4];
    uint32_t version;
    uint32_t quant_mode;
    uint32_t n_tensors;
    uint64_t meta_offset;
    uint64_t meta_len;
    uint64_t tok_offset;
    uint64_t tok_len;
};

struct IcpuDirEntry {
    char     name[96];
    uint32_t dtype;
    uint32_t ndim;
    uint32_t dims[4];
    uint64_t offset;
    uint64_t nbytes;
};

struct IlfmHeader {
    char     magic[4];
    uint32_t version;
    uint32_t n_tensors;
    uint32_t flags;
    uint64_t meta_offset;
    uint64_t meta_len;
};

struct IlfmDirEntry {
    char     name[64];
    uint32_t dtype;
    uint32_t ndim;
    uint32_t dims[4];
    uint64_t offset;
    uint64_t nbytes;
};
#pragma pack(pop)

static_assert(sizeof(IcpuHeader)   == 48,  "IcpuHeader size mismatch");
static_assert(sizeof(IcpuDirEntry) == 136, "IcpuDirEntry size mismatch");
static_assert(sizeof(IlfmHeader)   == 32,  "IlfmHeader size mismatch");
static_assert(sizeof(IlfmDirEntry) == 104, "IlfmDirEntry size mismatch");

static inline bool range_fits_u64(uint64_t off, uint64_t len, uint64_t total) {
    return off <= total && len <= total - off;
}

static inline bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t& out) {
    if (b != 0 && a > (std::numeric_limits<uint64_t>::max)() / b) return false;
    out = a * b;
    return true;
}

static inline bool add_u64_checked(uint64_t a, uint64_t b, uint64_t& out) {
    if (b > (std::numeric_limits<uint64_t>::max)() - a) return false;
    out = a + b;
    return true;
}

static inline bool align64_u64_checked(uint64_t x, uint64_t& out) {
    if (x > (std::numeric_limits<uint64_t>::max)() - 63u) return false;
    out = (x + 63u) & ~uint64_t(63u);
    return true;
}

static inline bool expected_tensor_min_bytes(
        uint32_t dtype_raw, uint32_t ndim, const uint32_t dims[4], uint64_t& min_bytes) {
    if (ndim == 0 || ndim > 4 || dtype_raw > (uint32_t)DTYPE_I8_G80_PACK) return false;
    for (uint32_t d = 0; d < ndim; ++d) {
        if (dims[d] == 0 || dims[d] > (uint32_t)(std::numeric_limits<int>::max)()) return false;
    }
    for (uint32_t d = ndim; d < 4; ++d) {
        if (dims[d] != 0) return false;
    }
    const TensorDtype dt = static_cast<TensorDtype>(dtype_raw);
    if (dt == DTYPE_F32 || dt == DTYPE_BF16_RAW || dt == DTYPE_I8_RAW) {
        uint64_t esz = (dt == DTYPE_F32) ? 4u : (dt == DTYPE_BF16_RAW ? 2u : 1u);
        uint64_t nelem = 1u;
        for (uint32_t d = 0; d < ndim; ++d) {
            if (!mul_u64_checked(nelem, (uint64_t)dims[d], nelem)) return false;
        }
        return mul_u64_checked(nelem, esz, min_bytes);
    }
    if (ndim != 2) return false;
    uint64_t N = (uint64_t)dims[0];
    uint64_t K = (uint64_t)dims[1];
    uint64_t N_pad = (N + 15u) & ~uint64_t(15u);
    if (N_pad > (uint64_t)(std::numeric_limits<int>::max)()) return false;

    if (dt == DTYPE_BF16_PACK) {
        uint64_t K_pad = (K + 1u) & ~uint64_t(1u);
        uint64_t nk = 0;
        return mul_u64_checked(N_pad, K_pad, nk) && mul_u64_checked(nk, 2u, min_bytes);
    }
    if (dt == DTYPE_F32_PACK) {
        uint64_t nk = 0;
        return mul_u64_checked(N_pad, K, nk) && mul_u64_checked(nk, 4u, min_bytes);
    }
    if (dt == DTYPE_I8_PACK) {
        uint64_t K_pad = (K + 3u) & ~uint64_t(3u);
        uint64_t nk = 0, data_sz = 0, sc_raw = 0, sc_sz = 0, rs_sz = 0, off2 = 0;
        if (!mul_u64_checked(N_pad, K_pad, nk)) return false;
        if (!align64_u64_checked(nk, data_sz)) return false;
        if (!mul_u64_checked(N_pad, sizeof(float), sc_raw)) return false;
        if (!add_u64_checked(data_sz, sc_raw, off2)) return false;
        if (!align64_u64_checked(off2, sc_sz)) return false;
        if (!mul_u64_checked(N_pad, sizeof(int32_t), rs_sz)) return false;
        return add_u64_checked(sc_sz, rs_sz, min_bytes);
    }
    if (dt == DTYPE_I8_G80_PACK) {
        uint64_t ng = (K + 79u) / 80u;
        uint64_t K_pad = 0, nk = 0, data_sz = 0, n_sc = 0, sc_raw = 0, off2 = 0, sc_sz = 0, rs_sz = 0;
        if (!mul_u64_checked(ng, 80u, K_pad)) return false;
        if (!mul_u64_checked(N_pad, K_pad, nk)) return false;
        if (!align64_u64_checked(nk, data_sz)) return false;
        if (!mul_u64_checked(N_pad, ng, n_sc)) return false;
        if (!mul_u64_checked(n_sc, sizeof(float), sc_raw)) return false;
        if (!add_u64_checked(data_sz, sc_raw, off2)) return false;
        if (!align64_u64_checked(off2, sc_sz)) return false;
        if (!mul_u64_checked(n_sc, sizeof(int32_t), rs_sz)) return false;
        return add_u64_checked(sc_sz, rs_sz, min_bytes);
    }
    return false;
}

static inline const CpuTensor& validate_tensor_dtype(const CpuTensor& t, uint32_t dmask) {
    if (((1u << (uint32_t)t.dtype) & dmask) == 0u) {
        throw std::runtime_error("Unexpected dtype for tensor: " + t.name);
    }
    return t;
}

static inline const CpuTensor& validate_tensor_1d(
        const CpuTensor& t, uint32_t expected_len, uint32_t dmask = DMASK_F32) {
    validate_tensor_dtype(t, dmask);
    if (t.ndim != 1 || (expected_len > 0 && t.dims[0] != expected_len)) {
        throw std::runtime_error("Unexpected 1D shape for tensor: " + t.name);
    }
    return t;
}

static inline const CpuTensor& validate_tensor_2d(
        const CpuTensor& t, uint32_t expected_rows, uint32_t expected_cols,
        uint32_t dmask = DMASK_LINEAR_ANY) {
    validate_tensor_dtype(t, dmask);
    if (t.ndim != 2 ||
        (expected_rows > 0 && t.dims[0] != expected_rows) ||
        (expected_cols > 0 && t.dims[1] != expected_cols)) {
        throw std::runtime_error("Unexpected 2D shape for tensor: " + t.name);
    }
    return t;
}

static inline const CpuTensor& validate_tensor_head_norm(
        const CpuTensor& t, uint32_t heads, uint32_t hd) {
    validate_tensor_dtype(t, DMASK_F32);
    const bool ok_2d = (t.ndim == 2 && t.dims[0] == heads && t.dims[1] == hd);
    const bool ok_1d = (t.ndim == 1 && t.dims[0] == heads * hd);
    if (!ok_2d && !ok_1d) {
        throw std::runtime_error("Unexpected head-norm shape for tensor: " + t.name);
    }
    return t;
}

struct IcpuModelStore {
    MmapFile mmap;
    uint32_t quant_mode = 0;
    std::string meta_json;
    std::vector<uint8_t> tok_blob;
    std::unordered_map<std::string, CpuTensor> tensors;
    std::vector<int8_t> bracket_codes;

    void load(const std::string& path) {
        tensors.clear();
        tok_blob.clear();
        bracket_codes.clear();
        mmap.open(path);
        if (mmap.size() < sizeof(IcpuHeader)) throw std::runtime_error("Truncated .icpu header");
        if ((reinterpret_cast<uintptr_t>(mmap.data()) & 63u) != 0) {
            throw std::runtime_error("Unaligned mmap base pointer (must be 64-byte aligned)");
        }

        const auto* hdr = reinterpret_cast<const IcpuHeader*>(mmap.data());
        if (std::memcmp(hdr->magic, "ICPU", 4) != 0 || hdr->version != 1) {
            throw std::runtime_error("Invalid .icpu magic or version: " + path);
        }
        quant_mode = hdr->quant_mode;
        constexpr uint64_t MAX_META_OR_TOK = 64ull * 1024ull * 1024ull;
        uint64_t dir_bytes = (uint64_t)hdr->n_tensors * (uint64_t)sizeof(IcpuDirEntry);
        if (!range_fits_u64(sizeof(IcpuHeader), dir_bytes, mmap.size())) {
            throw std::runtime_error("Truncated or corrupt .icpu directory table");
        }
        if (!range_fits_u64(hdr->meta_offset, hdr->meta_len, mmap.size()) ||
            !range_fits_u64(hdr->tok_offset,  hdr->tok_len,  mmap.size()) ||
            hdr->meta_len > MAX_META_OR_TOK || hdr->tok_len > MAX_META_OR_TOK) {
            throw std::runtime_error("Corrupt .icpu metadata/tokenizer bounds");
        }
        meta_json.assign(reinterpret_cast<const char*>(mmap.data() + hdr->meta_offset), (size_t)hdr->meta_len);
        tok_blob.assign(mmap.data() + hdr->tok_offset, mmap.data() + hdr->tok_offset + hdr->tok_len);

        const auto* dir = reinterpret_cast<const IcpuDirEntry*>(mmap.data() + sizeof(IcpuHeader));
        for (uint32_t i = 0; i < hdr->n_tensors; ++i) {
            const auto& e = dir[i];
            if (!range_fits_u64(e.offset, e.nbytes, mmap.size())) {
                throw std::runtime_error("Corrupt .icpu tensor bounds");
            }
            if ((e.offset & 63u) != 0) {
                throw std::runtime_error("Unaligned .icpu tensor offset (must be 64-byte aligned)");
            }
            uint64_t min_bytes = 0;
            if (!expected_tensor_min_bytes(e.dtype, e.ndim, e.dims, min_bytes) || e.nbytes < min_bytes) {
                throw std::runtime_error("Corrupt .icpu tensor shape/dtype/size");
            }
            CpuTensor t;
            t.name = std::string(e.name, strnlen(e.name, 96));
            if (t.name.empty()) {
                throw std::runtime_error("Empty .icpu tensor name");
            }
            t.dtype = static_cast<TensorDtype>(e.dtype);
            t.ndim = e.ndim;
            for (int d = 0; d < 4; ++d) t.dims[d] = e.dims[d];
            t.data = mmap.data() + e.offset;
            t.nbytes = e.nbytes;
            if (t.name == "duration_predictor.bracket_codes") {
                if (t.dtype != DTYPE_I8_RAW || t.ndim != 1 || t.nbytes > MAX_META_OR_TOK) {
                    throw std::runtime_error("Corrupt bracket_codes tensor");
                }
                bracket_codes.assign(t.i8(), t.i8() + t.dims[0]);
            }
            auto ins = tensors.emplace(t.name, std::move(t));
            if (!ins.second) {
                throw std::runtime_error("Duplicate .icpu tensor name: " + ins.first->first);
            }
        }
    }

    const CpuTensor& req(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing .icpu tensor: " + name);
        return it->second;
    }

    const CpuTensor& req_1d(const std::string& name, uint32_t len, uint32_t dmask = DMASK_F32) const {
        return validate_tensor_1d(req(name), len, dmask);
    }

    const CpuTensor& req_2d(const std::string& name, uint32_t rows, uint32_t cols, uint32_t dmask = DMASK_LINEAR_ANY) const {
        return validate_tensor_2d(req(name), rows, cols, dmask);
    }

    const CpuTensor& req_head_norm(const std::string& name, uint32_t heads, uint32_t hd) const {
        return validate_tensor_head_norm(req(name), heads, hd);
    }

    const CpuTensor* find(const std::string& name) const {
        auto it = tensors.find(name);
        return (it == tensors.end()) ? nullptr : &it->second;
    }
};

struct IlfmCodecStore {
    MmapFile mmap;
    uint32_t flags = 0;
    std::string meta_json;
    std::unordered_map<std::string, CpuTensor> tensors;

    void load(const std::string& path) {
        tensors.clear();
        mmap.open(path);
        if (mmap.size() < sizeof(IlfmHeader)) throw std::runtime_error("Truncated .ilfm header");
        if ((reinterpret_cast<uintptr_t>(mmap.data()) & 63u) != 0) {
            throw std::runtime_error("Unaligned mmap base pointer (must be 64-byte aligned)");
        }
        const auto* hdr = reinterpret_cast<const IlfmHeader*>(mmap.data());
        if (std::memcmp(hdr->magic, "ILFM", 4) != 0 || hdr->version != 1) {
            throw std::runtime_error("Invalid .ilfm magic or version: " + path);
        }
        flags = hdr->flags;
        constexpr uint64_t MAX_META_LEN = 64ull * 1024ull * 1024ull;
        uint64_t dir_bytes = (uint64_t)hdr->n_tensors * (uint64_t)sizeof(IlfmDirEntry);
        if (!range_fits_u64(sizeof(IlfmHeader), dir_bytes, mmap.size())) {
            throw std::runtime_error("Truncated or corrupt .ilfm directory table");
        }
        if (!range_fits_u64(hdr->meta_offset, hdr->meta_len, mmap.size()) || hdr->meta_len > MAX_META_LEN) {
            throw std::runtime_error("Corrupt .ilfm metadata bounds");
        }
        meta_json.assign(reinterpret_cast<const char*>(mmap.data() + hdr->meta_offset), (size_t)hdr->meta_len);
        const auto* dir = reinterpret_cast<const IlfmDirEntry*>(mmap.data() + sizeof(IlfmHeader));
        for (uint32_t i = 0; i < hdr->n_tensors; ++i) {
            const auto& e = dir[i];
            if (!range_fits_u64(e.offset, e.nbytes, mmap.size())) {
                throw std::runtime_error("Corrupt .ilfm tensor bounds");
            }
            if ((e.offset & 63u) != 0) {
                throw std::runtime_error("Unaligned .ilfm tensor offset (must be 64-byte aligned)");
            }
            uint64_t min_bytes = 0;
            if (!expected_tensor_min_bytes(e.dtype, e.ndim, e.dims, min_bytes) || e.nbytes < min_bytes) {
                throw std::runtime_error("Corrupt .ilfm tensor shape/dtype/size");
            }
            CpuTensor t;
            t.name = std::string(e.name, strnlen(e.name, 64));
            if (t.name.empty()) {
                throw std::runtime_error("Empty .ilfm tensor name");
            }
            t.dtype = static_cast<TensorDtype>(e.dtype);
            t.ndim = e.ndim;
            for (int d = 0; d < 4; ++d) t.dims[d] = e.dims[d];
            t.data = mmap.data() + e.offset;
            t.nbytes = e.nbytes;
            auto ins = tensors.emplace(t.name, std::move(t));
            if (!ins.second) {
                throw std::runtime_error("Duplicate .ilfm tensor name: " + ins.first->first);
            }
        }
    }

    const CpuTensor& req(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing .ilfm tensor: " + name);
        return it->second;
    }

    const CpuTensor& req_1d(const std::string& name, uint32_t len, uint32_t dmask = DMASK_F32) const {
        return validate_tensor_1d(req(name), len, dmask);
    }

    const CpuTensor& req_2d(const std::string& name, uint32_t rows, uint32_t cols, uint32_t dmask = DMASK_LINEAR_F32) const {
        return validate_tensor_2d(req(name), rows, cols, dmask);
    }

    const CpuTensor* find(const std::string& name) const {
        auto it = tensors.find(name);
        return (it == tensors.end()) ? nullptr : &it->second;
    }

    bool has_fast24k()   const { return find("dec.in_proj.weight") != nullptr; }
    bool has_dacvae48k() const { return find("dac.in_conv.w") != nullptr; }
};

// ============================================================================
// WAV Reader / Writer + Smooth Tanh Limiter + Resampler + ITU-R BS.1770 LUFS
//   - UTF-8 Windows path safe (Chinese/Japanese folder & filenames!)
//   - Supports PCM 8/16/24/32, IEEE float 32/64, WAVE_FORMAT_EXTENSIBLE (0xFFFE)
//   - Safe chunk scanning regardless of fmt/data chunk ordering + optional max_sec cap
// ============================================================================
inline std::vector<float> load_wav_mono(const std::string& path, int& out_sr, float max_sec = 0.0f) {
    std::ifstream f(utf8_to_fs_path(path), std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open WAV: " + path);
    std::streampos end_pos = f.tellg();
    if (end_pos < 12) throw std::runtime_error("Truncated RIFF/WAVE header: " + path);
    const uint64_t file_size = (uint64_t)end_pos;
    f.seekg(0, std::ios::beg);

    char riff[12];
    f.read(riff, 12);
    if (!f || std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(riff + 8, "WAVE", 4) != 0) {
        throw std::runtime_error("Invalid RIFF/WAVE header: " + path);
    }
    uint16_t audio_fmt = 0, channels = 0, bits = 0;
    uint32_t sr = 0;
    bool got_fmt = false, got_data = false;
    std::vector<uint8_t> raw_data;
    while (f && !(got_fmt && got_data)) {
        std::streampos hdr_pos = f.tellg();
        if (hdr_pos < 0 || (uint64_t)hdr_pos + 8u > file_size) break;
        char cid[4];
        uint32_t csz = 0;
        f.read(cid, 4);
        f.read(reinterpret_cast<char*>(&csz), 4);
        if (!f) break;
        uint64_t data_pos = (uint64_t)hdr_pos + 8u;
        if ((uint64_t)csz > file_size - data_pos) {
            throw std::runtime_error("Truncated WAV chunk: " + path);
        }
        if (std::memcmp(cid, "fmt ", 4) == 0) {
            constexpr uint32_t MAX_FMT_BYTES = 65536u;
            if (csz < 16u || csz > MAX_FMT_BYTES) {
                throw std::runtime_error("Corrupt WAV fmt chunk size: " + path);
            }
            std::vector<uint8_t> fb(csz);
            f.read(reinterpret_cast<char*>(fb.data()), (std::streamsize)csz);
            if (!f || (size_t)f.gcount() != (size_t)csz) {
                throw std::runtime_error("Truncated WAV fmt chunk: " + path);
            }
            std::memcpy(&audio_fmt, fb.data() + 0, 2);
            std::memcpy(&channels,  fb.data() + 2, 2);
            std::memcpy(&sr,        fb.data() + 4, 4);
            std::memcpy(&bits,      fb.data() + 14, 2);
            if (audio_fmt == 0xFFFE && csz >= 40) {
                std::memcpy(&audio_fmt, fb.data() + 24, 2);
            }
            got_fmt = true;
        } else if (std::memcmp(cid, "data", 4) == 0) {
            constexpr uint32_t MAX_WAV_BYTES = 256u * 1024u * 1024u;
            if (csz > MAX_WAV_BYTES) {
                throw std::runtime_error("WAV data chunk exceeds size limit: " + path);
            }
            raw_data.resize(csz);
            if (csz > 0) {
                f.read(reinterpret_cast<char*>(raw_data.data()), (std::streamsize)csz);
                if (!f || (size_t)f.gcount() != (size_t)csz) {
                    throw std::runtime_error("Truncated WAV data chunk: " + path);
                }
            }
            got_data = true;
        } else {
            f.seekg((std::streamoff)csz, std::ios::cur);
        }
        if (csz & 1u) {
            if (data_pos + (uint64_t)csz < file_size) f.seekg(1, std::ios::cur);
        }
    }
    if (!got_fmt || !got_data || sr == 0 || channels == 0 || bits == 0 || raw_data.empty()) {
        throw std::runtime_error("Corrupt or empty WAV: " + path);
    }
    if (sr < 8000u || sr > 384000u) {
        throw std::runtime_error("Unsupported WAV sample rate (" + std::to_string(sr) + " Hz): " + path);
    }
    if (channels > 16u) {
        throw std::runtime_error("Unsupported WAV channel count (" + std::to_string(channels) + "): " + path);
    }
    bool fmt_ok = (audio_fmt == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32)) ||
                  (audio_fmt == 3 && (bits == 32 || bits == 64));
    if (!fmt_ok) {
        throw std::runtime_error("Unsupported WAV format (fmt=" + std::to_string(audio_fmt) +
                                 ", bits=" + std::to_string(bits) + "): " + path);
    }
    out_sr = (int)sr;
    size_t bps = bits / 8;
    size_t frame_bytes = bps * channels;
    if ((raw_data.size() % frame_bytes) != 0) {
        throw std::runtime_error("Incomplete WAV frame data: " + path);
    }
    size_t n_frames = raw_data.size() / frame_bytes;
    if (max_sec > 0.0f) {
        size_t cap_frames = (size_t)std::llround((double)sr * (double)max_sec);
        if (cap_frames > 0 && n_frames > cap_frames) n_frames = cap_frames;
    }
    std::vector<float> mono(n_frames, 0.0f);
    for (size_t i = 0; i < n_frames; ++i) {
        double sum = 0.0;
        for (uint16_t c = 0; c < channels; ++c) {
            const uint8_t* p = raw_data.data() + (i * channels + c) * bps;
            double v = 0.0;
            if (audio_fmt == 1 && bits == 8) {
                v = ((double)p[0] - 128.0) / 128.0;
            } else if (audio_fmt == 1 && bits == 16) {
                int16_t s; std::memcpy(&s, p, 2); v = (double)s / 32768.0;
            } else if (audio_fmt == 1 && bits == 24) {
                int32_t s = ((int32_t)(int8_t)p[2] << 16) | ((int32_t)p[1] << 8) | p[0];
                v = (double)s / 8388608.0;
            } else if (audio_fmt == 1 && bits == 32) {
                int32_t s; std::memcpy(&s, p, 4); v = (double)s / 2147483648.0;
            } else if (audio_fmt == 3 && bits == 32) {
                float s; std::memcpy(&s, p, 4);
                v = std::isfinite(s) ? (double)s : 0.0;
            } else if (audio_fmt == 3 && bits == 64) {
                double s; std::memcpy(&s, p, 8);
                v = std::isfinite(s) ? s : 0.0;
            }
            sum += v;
        }
        float mv = (float)(sum / (double)channels);
        mono[i] = std::isfinite(mv) ? mv : 0.0f;
    }
    return mono;
}

inline std::vector<float> resample_sinc(const std::vector<float>& in, int src_sr, int dst_sr) {
    if (src_sr == dst_sr || in.empty()) return in;
    double ratio = (double)dst_sr / (double)src_sr;
    size_t out_n = (size_t)std::llround((double)in.size() * ratio);
    std::vector<float> out(out_n, 0.0f);
    constexpr int HALF_W = 32;
    constexpr double PI = 3.14159265358979323846;
    double cutoff = std::min(1.0, ratio);
    for (size_t i = 0; i < out_n; ++i) {
        double pos = (double)i / ratio;
        int c = (int)std::floor(pos);
        double acc = 0.0, wsum = 0.0;
        for (int k = -HALF_W; k <= HALF_W; ++k) {
            int idx = c + k;
            if (idx < 0 || idx >= (int)in.size()) continue;
            double dx = pos - (double)idx;
            if (std::abs(dx) >= (double)HALF_W) continue;
            double x = dx * cutoff;
            double s = (std::abs(x) < 1e-9) ? 1.0 : (std::sin(PI * x) / (PI * x));
            // 4-term Blackman-Harris window (-92 dB stopband, >123-132 dB audio-band fidelity)
            double t = (dx / (double)HALF_W + 1.0) * PI;
            double win = 0.35875 - 0.48829 * std::cos(t) + 0.14128 * std::cos(2.0 * t) - 0.01168 * std::cos(3.0 * t);
            double w = s * win * cutoff;
            acc += (double)in[(size_t)idx] * w;
            wsum += w;
        }
        out[i] = (wsum > 1e-12) ? (float)(acc / wsum) : 0.0f;
    }
    return out;
}

// ITU-R BS.1770-4 K-weighted loudness normalization to target_lufs (default -16.0) + ensure peak <= 1.0
inline void normalize_lufs_bs1770(std::vector<float>& wav, int sr, float target_lufs = -16.0f) {
    if (wav.size() < 400) return;
    // Stage 1 pre-filter (high shelf +4dB) & Stage 2 RLB high-pass (exact 48 kHz BS.1770-4 coeffs)
    double b1[3], a1[3], b2[3], a2[3];
    if (sr == 48000) {
        b1[0] = 1.53512485958697;  b1[1] = -2.69169618940638; b1[2] = 1.19839281085285;
        a1[0] = 1.0;               a1[1] = -1.69065929318241; a1[2] = 0.73248077421585;
        b2[0] = 1.0;               b2[1] = -2.0;              b2[2] = 1.0;
        a2[0] = 1.0;               a2[1] = -1.99004745483398; a2[2] = 0.99007225036621;
    } else {
        // Fallback bilinear approximation for non-48k
        double peak = 0.0;
        double e = 0.0;
        for (float v : wav) { e += (double)v * v; peak = std::max(peak, (double)std::abs(v)); }
        double lufs = -0.691 + 10.0 * std::log10(e / (double)wav.size() + 1e-12);
        double gain = std::pow(10.0, ((double)target_lufs - lufs) / 20.0);
        if (peak * gain > 1.0) gain = 1.0 / peak;
        for (float& v : wav) v = (float)(v * gain);
        return;
    }
    std::vector<double> z(wav.size());
    double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (size_t i = 0; i < wav.size(); ++i) {
        double x = wav[i];
        double y = b1[0] * x + b1[1] * x1 + b1[2] * x2 - a1[1] * y1 - a1[2] * y2;
        x2 = x1; x1 = x; y2 = y1; y1 = y;
        z[i] = y;
    }
    x1 = x2 = y1 = y2 = 0;
    for (size_t i = 0; i < z.size(); ++i) {
        double x = z[i];
        double y = b2[0] * x + b2[1] * x1 + b2[2] * x2 - a2[1] * y1 - a2[2] * y2;
        x2 = x1; x1 = x; y2 = y1; y1 = y;
        z[i] = y;
    }
    // 400 ms blocks, 75% overlap (100 ms step)
    size_t blk = (size_t)(sr * 0.4);
    size_t step = (size_t)(sr * 0.1);
    std::vector<double> energies;
    if (z.size() >= blk) {
        for (size_t off = 0; off + blk <= z.size(); off += step) {
            double s = 0.0;
            for (size_t j = 0; j < blk; ++j) s += z[off + j] * z[off + j];
            energies.push_back(s / (double)blk);
        }
    } else {
        double s = 0.0;
        for (double v : z) s += v * v;
        energies.push_back(s / (double)z.size());
    }
    // Absolute gate (-70 LUFS)
    double abs_thr = std::pow(10.0, (-70.0 + 0.691) / 10.0);
    double sum1 = 0.0; size_t cnt1 = 0;
    for (double e : energies) { if (e > abs_thr) { sum1 += e; ++cnt1; } }
    if (cnt1 == 0) return;
    double mean1 = sum1 / (double)cnt1;
    // Relative gate (-10 dB below ungated)
    double rel_thr = mean1 * 0.1;
    double sum2 = 0.0; size_t cnt2 = 0;
    for (double e : energies) { if (e > abs_thr && e > rel_thr) { sum2 += e; ++cnt2; } }
    double mean_e = (cnt2 > 0) ? (sum2 / (double)cnt2) : mean1;
    double lufs = -0.691 + 10.0 * std::log10(mean_e + 1e-12);
    double gain = std::pow(10.0, ((double)target_lufs - lufs) / 20.0);
    double peak = 0.0;
    for (float v : wav) peak = std::max(peak, (double)std::abs(v));
    if (peak * gain > 1.0 && peak > 0.0) gain = 1.0 / peak;
    for (float& v : wav) v = (float)(v * gain);
}

inline void soft_clip_limiter(std::vector<float>& wav, float threshold = 0.95f) {
    float peak = 0.0f;
    for (float v : wav) peak = std::max(peak, std::abs(v));
    if (peak <= threshold) return;
    float headroom = 1.0f - threshold;
    float inv_h = 1.0f / headroom;
    for (float& v : wav) {
        float av = std::abs(v);
        if (av > threshold) {
            float sign = (v >= 0.0f) ? 1.0f : -1.0f;
            v = sign * (threshold + headroom * std::tanh((av - threshold) * inv_h));
        }
    }
}

inline std::vector<uint8_t> encode_wav_pcm16(const float* samples, size_t n, int sample_rate) {
    uint32_t data_bytes = (uint32_t)(n * 2);
    uint32_t riff_size  = 36 + data_bytes;
    uint16_t audio_fmt = 1, channels = 1, bits = 16;
    uint32_t sr = (uint32_t)sample_rate;
    uint32_t byte_rate = sr * channels * (bits / 8);
    uint16_t block_align = channels * (bits / 8);

    std::vector<uint8_t> out(44 + data_bytes);
    uint8_t* p = out.data();
    std::memcpy(p + 0,  "RIFF", 4);       std::memcpy(p + 4,  &riff_size, 4);
    std::memcpy(p + 8,  "WAVE", 4);       std::memcpy(p + 12, "fmt ", 4);
    uint32_t fmt_sz = 16;                 std::memcpy(p + 16, &fmt_sz, 4);
    std::memcpy(p + 20, &audio_fmt, 2);   std::memcpy(p + 22, &channels, 2);
    std::memcpy(p + 24, &sr, 4);          std::memcpy(p + 28, &byte_rate, 4);
    std::memcpy(p + 32, &block_align, 2); std::memcpy(p + 34, &bits, 2);
    std::memcpy(p + 36, "data", 4);       std::memcpy(p + 40, &data_bytes, 4);

    int16_t* dst = reinterpret_cast<int16_t*>(p + 44);
    for (size_t i = 0; i < n; ++i) {
        float v = std::max(-1.0f, std::min(1.0f, samples[i]));
        dst[i] = (int16_t)std::lrintf(v * 32767.0f);
    }
    return out;
}

inline std::vector<uint8_t> encode_pcm16_le(const float* samples, size_t n) {
    std::vector<uint8_t> out(n * 2);
    int16_t* dst = reinterpret_cast<int16_t*>(out.data());
    for (size_t i = 0; i < n; ++i) {
        float v = std::max(-1.0f, std::min(1.0f, samples[i]));
        dst[i] = (int16_t)std::lrintf(v * 32767.0f);
    }
    return out;
}

inline void write_wav_pcm16(const std::string& path, const float* samples, size_t n, int sample_rate) {
    auto bytes = encode_wav_pcm16(samples, n, sample_rate);
    auto fp = utf8_to_fs_path(path);
    if (fp.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(fp.parent_path(), ec);
    }
    std::ofstream f(fp, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write WAV: " + path);
    f.write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize)bytes.size());
    if (!f) throw std::runtime_error("Failed writing WAV: " + path);
}

} // namespace ird_cpu
