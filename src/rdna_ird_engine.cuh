#pragma once

#include "rdna_ird_dit.cuh"
#include "rdna_ird_dacvae.cuh"
#include "rdna_ird_cpu_mb.hpp"
#include "rdna_ird_tokenizer.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// ============================================================================
// IrdEngine: Full Native RDNA-HIP Irodori-TTS v5-Small + DACVAE 48kHz Engine
//   - Precomputed 40-step AdaLN + Head-Major FP16 ContextKV Cache
//   - Per-CFG-Regime 1-Step GPU-Indexed HIP Graph Capture (zero WDDM stall!)
// ============================================================================

struct IrdSynthTimings {
    double tok_ms = 0.0;
    double ref_ms = 0.0;
    double enc_ms = 0.0;
    double dur_ms = 0.0;
    double dit_ms = 0.0;
    double ttfa_ms = 0.0;
    double dec_ms = 0.0;
    double total_ms = 0.0;
    int    frames = 0;
    int    trimmed_frames = 0;
    double audio_sec = 0.0;
};

struct CachedSpeaker {
    std::string source_path;
    bool is_embed = false;
    int  num_tokens = 0;
    std::vector<float> h_state;
    float* d_state = nullptr;
};

class IrdEngine {
public:
    RirdModelStore rird;
    RdacModelStore rdac;
    ird_tok::UnigramTokenizer tokenizer;
    IrdBlasCtx blas;
    hipStream_t stream = nullptr;

    ModernBertRunner         text_mb;
    ModernBertRunner         cap_mb;
    ConditionProjectorRunner text_proj;
    ConditionProjectorRunner voice_proj;
    ConditionProjectorRunner style_proj;
    LatentEncoderRunner      spk_enc;
    LatentEncoderRunner      pref_enc;
    DurationPredictorRunner  dur_pred;
    RfDitRunner              dit;
    DynamicPeftLora          lora;
    DacvaeRunner             dacvae;
    ird_cpu::CpuModernBertEngine cpu_mb;
    bool                     cpu_encoders_mode = false;
    bool                     startup_encoders_released = false;

    float*   d_ws = nullptr;
    size_t   ws_floats = 0;
    int32_t* d_ids_buf = nullptr;
    uint8_t* d_mask_buf = nullptr;
    size_t   ids_cap = 0;

    // Persistent grow-only per-request GPU buffers (eliminates ~18 hipMalloc/hipFree per request!)
    struct SynthBuffers {
        float *d_text = nullptr, *d_untag = nullptr, *d_voice = nullptr, *d_style = nullptr;
        float *d_pref = nullptr, *d_spk_zero = nullptr, *d_vvec = nullptr, *d_svec = nullptr;
        int32_t *d_pref_pos = nullptr, *d_step = nullptr;
        float *d_xt = nullptr, *d_xin = nullptr, *d_vout = nullptr;
        float *d_t_all = nullptr, *d_dt_all = nullptr, *d_mf_dt_all = nullptr, *d_sc_all = nullptr;
        float *d_spk_sc_all = nullptr;
        uint8_t *d_km_all = nullptr, *d_uu_all = nullptr;
        size_t cap_st = 0, cap_untag = 0, cap_sv = 0, cap_sst = 0;
        size_t cap_lat = 0, cap_steps = 0, cap_km = 0;
        bool fixed_init = false;

        // 8-entry LRU style_caption GPU cache (<1 MiB VRAM -> ~95%+ hit rate in multi-emotion dialogue!)
        static constexpr int STYLE_CACHE_SLOTS = 8;
        struct StyleCacheSlot {
            std::string text;
            std::vector<int32_t> ids;
            uint64_t lora_gen = UINT64_MAX;
            uint64_t last_use = 0;
            float* d_style = nullptr;
            float* d_svec  = nullptr;
            size_t cap_sst = 0;
        };
        StyleCacheSlot style_lru[STYLE_CACHE_SLOTS];
        uint64_t style_lru_clock = 0;

        // 16-entry LRU short-text GPU cache (<= 32 tokens, strictly < 2 MiB total VRAM -> 0 ms enc for backchannels!)
        static constexpr int    TEXT_CACHE_SLOTS = 16;
        static constexpr int    TEXT_CACHE_MAX_TOKENS = 32;
        static constexpr size_t TEXT_CACHE_BUF_BYTES = (size_t)TEXT_CACHE_MAX_TOKENS * 512u * sizeof(float); // 64 KiB
        static constexpr size_t TEXT_CACHE_MAX_BYTES = 1920u * 1024u; // 1.875 MiB (< 2 MiB hard ceiling)
        struct TextCacheSlot {
            std::string norm_text;
            bool has_untagged = false;
            uint64_t lora_gen = UINT64_MAX;
            uint64_t last_use = 0;
            float* d_text  = nullptr;
            float* d_untag = nullptr;
        };
        TextCacheSlot text_lru[TEXT_CACHE_SLOTS];
        uint64_t text_lru_clock = 0;
        size_t text_lru_bytes = 0;

        template <typename T>
        static void ensure_arr(T*& ptr, size_t& cap, size_t need, size_t min_cap) {
            if (need <= cap && ptr != nullptr) return;
            size_t new_cap = std::max(need, min_cap);
            if (ptr) {
                (void)hipFree(ptr);
                ptr = nullptr;
                cap = 0;
            }
            T* next_ptr = nullptr;
            HIP_CHECK(hipMalloc(&next_ptr, new_cap * sizeof(T)));
            ptr = next_ptr;
            cap = new_cap;
        }

        void ensure_fixed(hipStream_t st) {
            if (fixed_init) return;
            try {
                if (!d_pref)     HIP_CHECK(hipMalloc(&d_pref, 768 * sizeof(float)));
                if (!d_pref_pos) HIP_CHECK(hipMalloc(&d_pref_pos, sizeof(int32_t)));
                if (!d_spk_zero) HIP_CHECK(hipMalloc(&d_spk_zero, 768 * sizeof(float)));
                if (!d_vvec)     HIP_CHECK(hipMalloc(&d_vvec, 512 * sizeof(float)));
                if (!d_svec)     HIP_CHECK(hipMalloc(&d_svec, 512 * sizeof(float)));
                if (!d_step)     HIP_CHECK(hipMalloc(&d_step, sizeof(int32_t)));
                HIP_CHECK(hipMemsetAsync(d_pref, 0, 768 * sizeof(float), st));
                HIP_CHECK(hipMemsetAsync(d_pref_pos, 0, sizeof(int32_t), st));
                HIP_CHECK(hipMemsetAsync(d_spk_zero, 0, 768 * sizeof(float), st));
                fixed_init = true;
            } catch (...) {
                destroy();
                throw;
            }
        }

        void destroy() {
            auto f = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
            f(d_text); f(d_untag); f(d_voice); f(d_style);
            f(d_pref); f(d_spk_zero); f(d_vvec); f(d_svec);
            f(d_pref_pos); f(d_step);
            f(d_xt); f(d_xin); f(d_vout);
            f(d_t_all); f(d_dt_all); f(d_mf_dt_all); f(d_sc_all); f(d_spk_sc_all);
            f(d_km_all); f(d_uu_all);
            for (int i = 0; i < STYLE_CACHE_SLOTS; ++i) {
                f(style_lru[i].d_style);
                f(style_lru[i].d_svec);
                style_lru[i].cap_sst = 0;
                style_lru[i].text.clear();
                style_lru[i].ids.clear();
                style_lru[i].lora_gen = UINT64_MAX;
                style_lru[i].last_use = 0;
            }
            for (int i = 0; i < TEXT_CACHE_SLOTS; ++i) {
                f(text_lru[i].d_text);
                f(text_lru[i].d_untag);
                text_lru[i].norm_text.clear();
                text_lru[i].has_untagged = false;
                text_lru[i].lora_gen = UINT64_MAX;
                text_lru[i].last_use = 0;
            }
            style_lru_clock = 0;
            text_lru_clock = 0;
            text_lru_bytes = 0;
            cap_st = cap_untag = cap_sv = cap_sst = cap_lat = cap_steps = cap_km = 0;
            fixed_init = false;
        }
    } sb;

    // Persistent cross-request DiT 1-step HIP Graph LRU (16 slots) with exact GPU pointer validation!
    struct DitGraphPtrs {
        const void *d_xt = nullptr, *d_xin = nullptr, *d_vout = nullptr, *d_step = nullptr, *d_ws = nullptr;
        const void *d_adaln = nullptr, *d_ctx_kv16 = nullptr, *d_uu_all = nullptr, *d_km_all = nullptr;
        const void *d_sc_all = nullptr, *d_t_all = nullptr, *d_dt_all = nullptr, *d_spk_sc_all = nullptr;
        const void *d_f16_scratch = nullptr;
        bool operator==(const DitGraphPtrs& o) const {
            return d_xt == o.d_xt && d_xin == o.d_xin && d_vout == o.d_vout && d_step == o.d_step &&
                   d_ws == o.d_ws && d_adaln == o.d_adaln && d_ctx_kv16 == o.d_ctx_kv16 &&
                   d_uu_all == o.d_uu_all && d_km_all == o.d_km_all && d_sc_all == o.d_sc_all &&
                   d_t_all == o.d_t_all && d_dt_all == o.d_dt_all && d_spk_sc_all == o.d_spk_sc_all &&
                   d_f16_scratch == o.d_f16_scratch;
        }
    };
    struct DitGraphKey {
        int B_eff = 0, max_B = 0, S = 0, St = 0, Ss = 0, Sv = 0, Sst = 0, Sp = 0;
        bool has_untag = false;
        bool has_spk_scale = false;
        uint32_t rescale_k_bits = 0;
        uint32_t rescale_sigma_bits = 0;
        bool operator==(const DitGraphKey& o) const {
            return B_eff == o.B_eff && max_B == o.max_B && S == o.S && St == o.St &&
                   Ss == o.Ss && Sv == o.Sv && Sst == o.Sst && Sp == o.Sp &&
                   has_untag == o.has_untag && has_spk_scale == o.has_spk_scale &&
                   rescale_k_bits == o.rescale_k_bits && rescale_sigma_bits == o.rescale_sigma_bits;
        }
    };
    struct DitGraphLru {
        static constexpr int MAX_SLOTS = 16;
        struct Entry {
            bool valid = false;
            DitGraphKey key{};
            DitGraphPtrs ptrs{};
            hipGraphExec_t exec = nullptr;
            uint64_t last_use = 0;
        };
        Entry slots[MAX_SLOTS];
        uint64_t clock = 0;

        void clear(hipStream_t st = nullptr) {
            bool any = false;
            for (int i = 0; i < MAX_SLOTS; ++i) if (slots[i].exec) { any = true; break; }
            if (any && st) (void)hipStreamSynchronize(st);
            for (int i = 0; i < MAX_SLOTS; ++i) {
                if (slots[i].exec) {
                    (void)hipGraphExecDestroy(slots[i].exec);
                    slots[i].exec = nullptr;
                }
                slots[i] = Entry{};
            }
            clock = 0;
        }

        void purge_stale_ptrs(const DitGraphPtrs& cur, hipStream_t st = nullptr) {
            bool synced = false;
            for (int i = 0; i < MAX_SLOTS; ++i) {
                if (slots[i].valid && !(slots[i].ptrs == cur)) {
                    if (!synced && st) { (void)hipStreamSynchronize(st); synced = true; }
                    if (slots[i].exec) (void)hipGraphExecDestroy(slots[i].exec);
                    slots[i] = Entry{};
                }
            }
        }

        hipGraphExec_t find(const DitGraphKey& key, const DitGraphPtrs& ptrs) {
            for (int i = 0; i < MAX_SLOTS; ++i) {
                if (slots[i].valid && slots[i].exec && slots[i].key == key && slots[i].ptrs == ptrs) {
                    slots[i].last_use = ++clock;
                    return slots[i].exec;
                }
            }
            return nullptr;
        }

        void insert(const DitGraphKey& key, const DitGraphPtrs& ptrs, hipGraphExec_t ge, hipStream_t st = nullptr) {
            int victim = 0;
            uint64_t best_lu = UINT64_MAX;
            for (int i = 0; i < MAX_SLOTS; ++i) {
                if (!slots[i].valid) { victim = i; break; }
                if (slots[i].key == key && slots[i].ptrs == ptrs) { victim = i; break; }
                if (slots[i].last_use < best_lu) { best_lu = slots[i].last_use; victim = i; }
            }
            if (slots[victim].exec) {
                if (st) (void)hipStreamSynchronize(st);
                (void)hipGraphExecDestroy(slots[victim].exec);
            }
            slots[victim].valid = true;
            slots[victim].key = key;
            slots[victim].ptrs = ptrs;
            slots[victim].exec = ge;
            slots[victim].last_use = ++clock;
        }
    } dit_graphs;

    std::unordered_map<std::string, CachedSpeaker> voices;
    std::string default_voice;
    std::mutex synth_mtx;
    bool loaded = false;

    ~IrdEngine() { destroy(); }

    void destroy() {
        dit_graphs.clear(stream);
        dacvae.clear_decode_graphs(stream);
        for (auto& [k, v] : voices) {
            if (v.d_state) { (void)hipFree(v.d_state); v.d_state = nullptr; }
        }
        voices.clear();
        sb.destroy();
        cpu_mb.shutdown();
        if (d_ws)       { (void)hipFree(d_ws);       d_ws = nullptr;       ws_floats = 0; }
        if (d_ids_buf)  { (void)hipFree(d_ids_buf);  d_ids_buf = nullptr;  ids_cap = 0; }
        if (d_mask_buf) { (void)hipFree(d_mask_buf); d_mask_buf = nullptr; }
        lora.destroy();
        dacvae.destroy();
        blas.destroy();
        if (stream) { (void)hipStreamDestroy(stream); stream = nullptr; }
        loaded = false;
    }

    static constexpr size_t BASE_WS_FLOATS = 38ULL * 1024 * 1024; // 152 MiB unified shared scratch (-88 MiB VRAM vs 240 MiB!)

    void ensure_ws(size_t floats) {
        if (floats > ws_floats || d_ws == nullptr) {
            size_t cap = std::max(floats, BASE_WS_FLOATS);
            if (d_ws) {
                dit_graphs.clear(stream);
                dacvae.clear_decode_graphs(stream);
                (void)hipFree(d_ws);
                d_ws = nullptr;
                ws_floats = 0;
            }
            float* next_ptr = nullptr;
            HIP_CHECK(hipMalloc(&next_ptr, cap * sizeof(float)));
            d_ws = next_ptr;
            ws_floats = cap;
        }
    }

    void shrink_ws_to_base() {
        bool shrunk_ws = false;
        if (ws_floats > 50ULL * 1024 * 1024) {
            dit_graphs.clear(stream);
            dacvae.clear_decode_graphs(stream);
            if (d_ws) { (void)hipFree(d_ws); d_ws = nullptr; ws_floats = 0; }
            ensure_ws(BASE_WS_FLOATS);
            shrunk_ws = true;
        }
        // Check oversized DiT/BLAS grow-only buffers (clear graphs BEFORE freeing any buffer!)
        bool need_dit_shrink =
            (dit.ctx_kv16_cap > 16ULL * 1024 * 1024 && dit.d_ctx_kv16 != nullptr) ||
            (dit.adaln_cap_steps > 48 && dit.d_adaln_table != nullptr);
        bool need_blas_shrink = (blas.f16_scratch_elems > 4ULL * 1024 * 1024 && blas.d_f16_scratch != nullptr);
        if (need_dit_shrink || need_blas_shrink) {
            dit_graphs.clear(stream);
            (void)dit.shrink_to_base();
            (void)blas.shrink_f16_scratch_to_base();
        }
        (void)shrunk_ws;
    }

    void ensure_ids(size_t n) {
        if (n > ids_cap || d_ids_buf == nullptr || d_mask_buf == nullptr) {
            size_t cap = std::max(n, (size_t)4096);
            if (d_ids_buf)  { (void)hipFree(d_ids_buf);  d_ids_buf  = nullptr; }
            if (d_mask_buf) { (void)hipFree(d_mask_buf); d_mask_buf = nullptr; }
            ids_cap = 0;
            int32_t* next_ids = nullptr;
            uint8_t* next_msk = nullptr;
            HIP_CHECK(hipMalloc(&next_ids, cap * sizeof(int32_t)));
            if (hipMalloc(&next_msk, cap * sizeof(uint8_t)) != hipSuccess) {
                (void)hipFree(next_ids);
                throw std::runtime_error("HIP OOM allocating d_mask_buf");
            }
            d_ids_buf = next_ids;
            d_mask_buf = next_msk;
            ids_cap = cap;
        }
    }

    void load(
            const std::string& rird_path,
            const std::string& rdac_path,
            const std::string& lora_dir = "",
            float lora_scale = 1.0f,
            bool cpu_encoders = false,
            int cpu_threads = 0,
            bool defer_startup_to_ws = false) {
        HIP_CHECK(hipStreamCreate(&stream));
        blas.init(stream);
        cpu_encoders_mode = cpu_encoders;
        startup_encoders_released = false;

        rird.load(rird_path, cpu_encoders, defer_startup_to_ws);
        rdac.load(rdac_path, cpu_encoders, defer_startup_to_ws);
        tokenizer.load_from_blob(rird.tok_blob.data(), rird.tok_blob.size());

        // Allocate ONE unified 240 MiB shared GPU workspace (reused by LoRA patching, startup encoders, DiT, and DACVAE!)
        ensure_ws(BASE_WS_FLOATS);
        ensure_ids(4096);

        if (cpu_encoders) {
            cpu_mb.init(cpu_threads);
            std::fprintf(stderr, "[IrdEngine] CPU ModernBERT enabled (%s, %d threads, host_mb=%.1f MiB)\n",
                         cpu_mb.isa_name(), cpu_mb.thread_count(), rird.cpu_arena_bytes / (1024.0 * 1024.0));
        }

        if (!lora_dir.empty()) {
            int n_patched = lora.load(blas, rird, lora_dir, lora_scale, d_ws, ws_floats);
            std::fprintf(stderr, "[IrdEngine] Loaded Zero-VRAM Dynamic PEFT LoRA (%d tensors, default_scale=%.3f)\n", n_patched, lora_scale);
        }

        text_mb.bind(rird, "pretrained_text_backbone");
        cap_mb.bind(rird, "pretrained_caption_backbone");
        text_proj.bind(rird, "text_encoder", "text_norm");
        voice_proj.bind(rird, "caption_encoder", "caption_norm");
        style_proj.bind(rird, "style_encoder", "style_norm");
        if (!defer_startup_to_ws) {
            spk_enc.bind(rird, "speaker_encoder", "speaker_norm");
        }
        if (!cpu_encoders) {
            pref_enc.bind(rird, "prefix_encoder", "prefix_norm");
        }
        dur_pred.bind(rird);
        dit.bind(rird);
        dacvae.bind(rdac);
        // Note: tune_dit_gemms() runs ONLY inside warmup_api() so CLI startup pays ZERO autotune latency!
        loaded = true;
    }

    // Batch-register all startup --voice-wav voices using the shared 240 MiB d_ws arena
    // (Phase A: DACVAE enc in d_ws -> host latents; Phase B: speaker_encoder in d_ws -> GPU speaker state)
    // -> ZERO extra hipMalloc/hipFree, ZERO 220+488 MiB HIP memory pool bloat!
    void register_voice_wavs_batch(
            const std::vector<std::pair<std::string, std::string>>& voice_wavs,
            float max_ref_sec = 120.0f) {
        if (voice_wavs.empty()) return;
        if (rdac.deferred_enc.empty() && rird.deferred_startup.empty()) {
            for (const auto& [name, path] : voice_wavs) {
                auto tv0 = std::chrono::steady_clock::now();
                const auto& cs = register_voice_wav(name, path, max_ref_sec);
                double vms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                std::fprintf(stderr, "[rdna_irodori] Registered WAV voice '%s' (%d spk tokens, %.1f ms)\n",
                             name.c_str(), cs.num_tokens, vms);
            }
            return;
        }

        ensure_ws(BASE_WS_FLOATS);
        size_t ws_bytes = ws_floats * sizeof(float);

        struct PendingLat {
            std::string name;
            std::string path;
            int T_lat = 0;
            std::vector<float> lat;
            double enc_ms = 0.0;
        };
        std::vector<PendingLat> pending;
        pending.reserve(voice_wavs.size());

        // Phase A: Load DACVAE encoder (104.1 MiB) into d_ws[0..used_a], encode all WAVs using d_ws[used_a..]
        {
            struct InvA { RdacModelStore& s; ~InvA() { s.invalidate_deferred_encoder(); } } inv_a{rdac};
            size_t used_a = rdac.load_deferred_encoder_into_ws(d_ws, ws_bytes);
            size_t off_a_f = (used_a + 3u) / 4u;
            float* scr_a = d_ws + off_a_f;
            size_t scr_a_f = (ws_floats > off_a_f) ? (ws_floats - off_a_f) : 0;

            for (const auto& [name, path] : voice_wavs) {
                auto tv0 = std::chrono::steady_clock::now();
                auto wav = ird_load_wav(path);
                std::vector<float> w48 = ird_resample_mono(wav.samples, wav.sample_rate, 48000);
                size_t max_samp = (size_t)(max_ref_sec * 48000.0f);
                if (max_ref_sec > 0.0f && w48.size() > max_samp) w48.resize(max_samp);
                if (w48.empty()) {
                    throw std::runtime_error("Reference WAV resampled to zero frames: " + path);
                }
                ird_normalize_lufs_48k(w48, -16.0f);

                PendingLat pl;
                pl.name = name;
                pl.path = path;
                pl.lat = dacvae.encode_waveform_host(blas, w48, pl.T_lat, scr_a, scr_a_f);
                if (pl.T_lat <= 0 || pl.lat.empty()) {
                    throw std::runtime_error("Reference WAV encoded to zero latent frames: " + path);
                }
                pl.enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                pending.push_back(std::move(pl));
            }
        }

        // Phase B: Overwrite d_ws[0..used_b] with speaker_encoder (115.6 MiB), apply any deferred speaker LoRA,
        // then encode all latents into tiny GPU states!
        {
            struct InvB { RirdModelStore& s; ~InvB() { s.invalidate_deferred_startup(); } } inv_b{rird};
            size_t used_b = rird.load_deferred_startup_into_ws(d_ws, ws_bytes);
            size_t off_b_f = (used_b + 3u) / 4u;
            if (lora.has_pending_speaker_lora()) {
                float* d_lora_sub = d_ws + off_b_f;
                size_t lora_sub_f = (ws_floats > off_b_f) ? (ws_floats - off_b_f) : 0;
                int n_spk_patched = lora.apply_pending_speaker_lora(blas, rird, d_lora_sub, lora_sub_f);
                if (n_spk_patched > 0) {
                    std::fprintf(stderr, "[IrdEngine] Applied %d deferred speaker_encoder LoRA tensor(s) in Phase B\n", n_spk_patched);
                }
            }
            spk_enc.bind(rird, "speaker_encoder", "speaker_norm");

            for (const auto& pl : pending) {
                auto tv1 = std::chrono::steady_clock::now();
                int P = (pl.T_lat + 3) / 4;
                int Ss = P + 1;
                size_t lat_f = ((pl.lat.size() + 63u) & ~size_t(63u));
                size_t enc_ws = (size_t)P * (128 + 768 * 8 + 1996 * 2) + 4096;
                if (off_b_f + lat_f + enc_ws > ws_floats) {
                    throw std::runtime_error("Shared GPU workspace too small for deferred speaker_encoder scratch");
                }
                float* d_lat = d_ws + off_b_f;
                float* d_sub = d_lat + lat_f;
                HIP_CHECK(hipMemcpyAsync(d_lat, pl.lat.data(), pl.lat.size() * sizeof(float), hipMemcpyHostToDevice, stream));

                auto& entry = voices[pl.name];
                if (entry.d_state) { (void)hipFree(entry.d_state); entry.d_state = nullptr; }
                entry.source_path = pl.path;
                entry.is_embed = false;
                entry.num_tokens = Ss;
                HIP_CHECK(hipMalloc(&entry.d_state, (size_t)Ss * 768 * sizeof(float)));

                spk_enc.forward(blas, d_lat, pl.T_lat, true, entry.d_state, d_sub);
                entry.h_state.resize((size_t)Ss * 768);
                HIP_CHECK(hipMemcpyAsync(entry.h_state.data(), entry.d_state, entry.h_state.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
                HIP_CHECK(hipStreamSynchronize(stream));
                if (default_voice.empty()) default_voice = pl.name;

                double tot_ms = pl.enc_ms + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv1).count();
                std::fprintf(stderr, "[rdna_irodori] Registered WAV voice '%s' (%d spk tokens, %.1f ms, 0-alloc d_ws overlay)\n",
                             pl.name.c_str(), entry.num_tokens, tot_ms);
            }
        }
        startup_encoders_released = true;
    }

    // Frees startup-only GPU encoder arenas (speaker_encoder 115.6 MiB + DACVAE encoder 104.1 MiB)
    // and oversized encode scratch after voice registration completes (0 ms inference cost!).
    // Prunes cached startup speaker_encoder targets from DynamicPeftLora first so d_startup_arena is ALWAYS freed!
    size_t release_startup_encoders() {
        size_t pruned = lora.prune_speaker_targets();
        if (pruned > 0) {
            std::fprintf(stderr,
                "[IrdEngine] Pruned %zu startup speaker_encoder LoRA target(s) after voice registration\n", pruned);
        }
        size_t freed = 0;
        if (lora.targets_arena(rird.d_startup_arena, rird.startup_arena_bytes)) {
            std::fprintf(stderr,
                "[IrdEngine][WARN] Retaining startup speaker_encoder arena (%.1f MiB) because active LoRA targets it\n",
                rird.startup_arena_bytes / (1024.0 * 1024.0));
        } else {
            freed += rird.startup_arena_bytes;
            rird.release_startup_encoders();
        }
        freed += rdac.enc_arena_bytes;
        rdac.release_encoder();
        dacvae.destroy(); // release encode-sized scratch so decoder allocates only what it needs
        startup_encoders_released = true;
        return freed;
    }

    size_t gpu_weights_bytes() const {
        return rird.arena_bytes + rird.startup_arena_bytes + rdac.arena_bytes + rdac.enc_arena_bytes;
    }

    const CachedSpeaker& register_voice_wav(const std::string& name, const std::string& wav_path, float max_ref_sec = 120.0f) {
        if (startup_encoders_released) {
            throw std::runtime_error("Cannot register WAV voice after startup encoders were released");
        }
        auto wav = ird_load_wav(wav_path);
        std::vector<float> w48 = ird_resample_mono(wav.samples, wav.sample_rate, 48000);
        size_t max_samp = (size_t)(max_ref_sec * 48000.0f);
        if (max_ref_sec > 0.0f && w48.size() > max_samp) w48.resize(max_samp);
        if (w48.empty()) {
            throw std::runtime_error("Reference WAV resampled to zero frames: " + wav_path);
        }
        ird_normalize_lufs_48k(w48, -16.0f);

        int T_lat = 0;
        auto ref_lat = dacvae.encode_waveform_host(blas, w48, T_lat);
        if (T_lat <= 0 || ref_lat.empty()) {
            throw std::runtime_error("Reference WAV encoded to zero latent frames: " + wav_path);
        }

        struct DevGuard { float* p = nullptr; ~DevGuard() { if (p) (void)hipFree(p); } } d_lat_g;
        HIP_CHECK(hipMalloc(&d_lat_g.p, ref_lat.size() * sizeof(float)));
        HIP_CHECK(hipMemcpyAsync(d_lat_g.p, ref_lat.data(), ref_lat.size() * sizeof(float), hipMemcpyHostToDevice, stream));

        int P = (T_lat + 3) / 4;
        int Ss = P + 1;
        size_t enc_ws = (size_t)P * (128 + 768 * 8 + 1996 * 2) + 4096;
        ensure_ws(enc_ws);

        DevGuard d_state_g;
        HIP_CHECK(hipMalloc(&d_state_g.p, (size_t)Ss * 768 * sizeof(float)));
        spk_enc.forward(blas, d_lat_g.p, T_lat, true, d_state_g.p, d_ws);
        std::vector<float> h_state((size_t)Ss * 768);
        HIP_CHECK(hipMemcpyAsync(h_state.data(), d_state_g.p, h_state.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));

        auto& entry = voices[name];
        if (entry.d_state) { (void)hipFree(entry.d_state); entry.d_state = nullptr; }
        entry.source_path = wav_path;
        entry.is_embed = false;
        entry.num_tokens = Ss;
        entry.d_state = d_state_g.p;
        d_state_g.p = nullptr;
        entry.h_state = std::move(h_state);

        if (default_voice.empty()) default_voice = name;
        return entry;
    }

    const CachedSpeaker& register_voice_embed(const std::string& name, const std::string& embed_path) {
        SafetensorsFile sf;
        sf.open(embed_path);
        std::string key;
        for (const auto& [k, e] : sf.entries) {
            if (!e.shape.empty() && e.shape.back() == 768) { key = k; break; }
        }
        if (key.empty()) throw std::runtime_error("No [*, 768] speaker embedding found in .speaker.safetensors");
        auto vec = sf.read_f32(key);
        int Ss = (int)(vec.size() / 768);
        if (Ss <= 0 || vec.size() != (size_t)Ss * 768)
            throw std::runtime_error("Invalid speaker embedding dimensions");

        auto& entry = voices[name];
        if (entry.d_state) { (void)hipFree(entry.d_state); entry.d_state = nullptr; }
        entry.source_path = embed_path;
        entry.is_embed = true;
        entry.num_tokens = Ss;
        entry.h_state = std::move(vec);
        HIP_CHECK(hipMalloc(&entry.d_state, entry.h_state.size() * sizeof(float)));
        HIP_CHECK(hipMemcpy(entry.d_state, entry.h_state.data(), entry.h_state.size() * sizeof(float), hipMemcpyHostToDevice));
        if (default_voice.empty()) default_voice = name;
        return entry;
    }

    void encode_text_seq(
            const ModernBertRunner& mb,
            const ConditionProjectorRunner& proj,
            const std::vector<int32_t>& ids,
            bool present,
            float* d_out_512,
            float* d_mb_raw_768 = nullptr) {
        int S = (int)ids.size();
        if (S <= 0) return;
        if (!present && !d_mb_raw_768) {
            // ConditionProjectorRunner masks rows with all-zero mask then applies RMSNorm(0) == 0.0f (bit-exact!)
            HIP_CHECK(hipMemsetAsync(d_out_512, 0, (size_t)S * 512 * sizeof(float), stream));
            return;
        }
        ensure_ids((size_t)S * 2);

        size_t mb_ws_need = (size_t)S * (768 * 10 + 3072 * 3) + 4096;
        ensure_ws(mb_ws_need + (size_t)S * 768);
        float* d_raw = d_mb_raw_768 ? d_mb_raw_768 : d_ws;
        float* d_sub = d_mb_raw_768 ? d_ws : (d_ws + (size_t)S * 768);

        if (mb.tok_emb->is_host) {
            std::vector<uint8_t> safe_m((size_t)S, present ? 1 : 0);
            if (!present && S > 0) safe_m[0] = 1;
            std::vector<float> h_raw;
            cpu_mb.forward_packed(mb, ids, safe_m, {S}, h_raw);
            // Stream-ordered upload + sync BEFORE stack-resident h_raw leaves scope!
            HIP_CHECK(hipMemcpyAsync(d_raw, h_raw.data(), h_raw.size() * sizeof(float), hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
        } else {
            // Device-side mask construction via hipMemsetAsync -> ZERO host stack UAF!
            if (present) {
                HIP_CHECK(hipMemsetAsync(d_mask_buf, 1, (size_t)S, stream));
            } else {
                HIP_CHECK(hipMemsetAsync(d_mask_buf, 0, (size_t)S, stream));
                if (S > 0) HIP_CHECK(hipMemsetAsync(d_mask_buf, 1, 1, stream));
            }
            HIP_CHECK(hipMemcpyAsync(d_ids_buf, ids.data(), (size_t)S * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            mb.forward(blas, d_ids_buf, d_mask_buf, S, d_raw, d_sub);
        }

        // Exact device-side real mask for ConditionProjector (no stack host vector!)
        HIP_CHECK(hipMemsetAsync(d_mask_buf, present ? 1 : 0, (size_t)S, stream));
        proj.forward(blas, d_raw, d_mask_buf, S, d_out_512, d_sub);
    }

    // Generalized batched CPU ModernBERT pair (reads 450 MiB weights ONLY ONCE for {text, untag} OR {voice, style}!)
    void encode_pair_cpu(
            const ModernBertRunner& mb,
            const ConditionProjectorRunner& proj_a,
            const ConditionProjectorRunner& proj_b,
            const std::vector<int32_t>& ids_a,
            const std::vector<int32_t>& ids_b,
            float* d_out_a,
            float* d_out_b) {
        int Sa = (int)ids_a.size(), Sb = (int)ids_b.size();
        int M = Sa + Sb;
        std::vector<int32_t> ids_cat;
        ids_cat.reserve((size_t)M);
        ids_cat.insert(ids_cat.end(), ids_a.begin(), ids_a.end());
        ids_cat.insert(ids_cat.end(), ids_b.begin(), ids_b.end());
        std::vector<uint8_t> mask_cat((size_t)M, 1);

        std::vector<float> h_raw;
        cpu_mb.forward_packed(mb, ids_cat, mask_cat, {Sa, Sb}, h_raw);

        int Smax = std::max(Sa, Sb);
        ensure_ids((size_t)Smax * 2);
        ensure_ws((size_t)M * 768 + (size_t)Smax * 4096 + 4096);
        float* d_raw = d_ws;
        float* d_sub = d_ws + (size_t)M * 768;
        HIP_CHECK(hipMemcpyAsync(d_raw, h_raw.data(), h_raw.size() * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemsetAsync(d_mask_buf, 1, (size_t)Smax, stream));
        proj_a.forward(blas, d_raw, d_mask_buf, Sa, d_out_a, d_sub);
        proj_b.forward(blas, d_raw + (size_t)Sa * 768, d_mask_buf, Sb, d_out_b, d_sub);
    }

    template <typename HeaderFn, typename ChunkFn>
    void synthesize_streaming(
            const IrdSynthParams& p,
            const std::string& voice_name,
            int first_chunk_lat,
            HeaderFn&& on_header,
            ChunkFn&& on_chunk,
            IrdSynthTimings* timings_out = nullptr,
            const float* external_init_noise = nullptr,
            std::vector<float>* out_latents_raw = nullptr,
            const std::function<bool()>& cancel_check = {}) {
        std::lock_guard<std::mutex> lk(synth_mtx);
        if (cancel_check && cancel_check()) return;
        using Clock = std::chrono::steady_clock;
        auto ms_since = [](auto t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); };
        // Fine-grained length bucketing: S aligned to 4 (<=3f / <3% max FLOP waste!), context lengths aligned to 8!
        auto bucket4 = [](int v) -> int { return std::max(4, ((v + 3) / 4) * 4); };
        auto bucket8 = [](int v) -> int { return std::max(8, ((v + 7) / 8) * 8); };
        auto t_all0 = Clock::now();
        IrdSynthTimings tm{};

        // 1. Tokenize
        auto t0 = Clock::now();
        std::string norm_text = ird_tok::normalize_text(p.text, true);
        if (norm_text.empty()) throw std::runtime_error("Empty text after normalization");
        auto text_ids = tokenizer.encode(norm_text, true);
        if (text_ids.size() > 1024) throw std::runtime_error("Text exceeds 1024 token limit");

        // Apply per-request LoRA scale BEFORE checking caches (0.000ms no-op when unchanged!)
        if (lora.loaded()) {
            float target_scale = (p.lora_scale >= 0.0f) ? p.lora_scale : lora.default_scale;
            if (target_scale != 0.0f && d_ws == nullptr) {
                ensure_ws(BASE_WS_FLOATS);
            }
            if (lora.set_scale(blas, target_scale, d_ws, ws_floats)) {
                std::fprintf(stderr, "[IrdEngine] Dynamic LoRA scale -> %.3f\n", target_scale);
            }
        }

        bool has_voice_cap = !p.voice_caption.empty();
        bool has_style_cap = !p.style_caption.empty();
        auto voice_ids = tokenizer.encode("Voice: " + p.voice_caption, true);
        int style_hit_slot = -1;
        if (has_style_cap) {
            for (int si = 0; si < SynthBuffers::STYLE_CACHE_SLOTS; ++si) {
                const auto& slot = sb.style_lru[si];
                if (slot.d_style && slot.d_svec && !slot.ids.empty() &&
                    slot.lora_gen == lora.patch_generation && slot.text == p.style_caption) {
                    style_hit_slot = si;
                    break;
                }
            }
        }
        std::vector<int32_t> style_ids = (style_hit_slot >= 0)
            ? sb.style_lru[style_hit_slot].ids
            : tokenizer.encode("Style: " + p.style_caption, true);
        if (voice_ids.size() > 256 || style_ids.size() > 256)
            throw std::runtime_error("Caption exceeds 256 token limit");

        const CachedSpeaker* spk = nullptr;
        std::string vn = voice_name.empty() ? default_voice : voice_name;
        if (!vn.empty() && !has_voice_cap) {
            auto it = voices.find(vn);
            if (it == voices.end()) throw std::runtime_error("Unknown voice: " + vn);
            spk = &it->second;
        }
        bool has_spk = (spk != nullptr);

        float text_scale = std::max(0.0f, p.cfg_scale_text);
        bool needs_tag_branch = (!dit.is_meanflow) &&
            (p.cfg_scale_tag != text_scale || (text_scale > 0.0f && p.cfg_min_t_tag > p.cfg_min_t));
        std::string stripped_str;
        bool has_untagged = needs_tag_branch && ird_tok::tag_dropout_text(norm_text, stripped_str);
        std::vector<int32_t> untag_ids;
        if (has_untagged) {
            untag_ids = tokenizer.encode(stripped_str, true);
            if (untag_ids.size() > 1024) has_untagged = false;
        }
        tm.tok_ms = ms_since(t0);

        // 2. Encode conditions (8-token bucketed context padding + 16-slot short-text LRU + 8-slot style LRU + batched cap_mb!)
        auto t_enc0 = Clock::now();
        int St_raw  = (int)text_ids.size();
        int Su_raw  = has_untagged ? (int)untag_ids.size() : 0;
        int St_act  = std::max(St_raw, Su_raw);
        int St_pad  = bucket8(St_act);
        int Sv_raw  = (int)voice_ids.size();
        int Sv_pad  = bucket8(Sv_raw);
        int Sst_raw = (int)style_ids.size();
        int Sst_pad = bucket8(Sst_raw);
        int Ss = has_spk ? spk->num_tokens : 1;
        int Sp = 1;

        sb.ensure_fixed(stream);
        SynthBuffers::ensure_arr(sb.d_text,  sb.cap_st,  (size_t)St_pad * 512,  256 * 512);
        if (has_untagged) {
            SynthBuffers::ensure_arr(sb.d_untag, sb.cap_untag, (size_t)St_pad * 512, 256 * 512);
        }
        SynthBuffers::ensure_arr(sb.d_voice, sb.cap_sv,  (size_t)Sv_pad * 512,  64 * 512);
        SynthBuffers::ensure_arr(sb.d_style, sb.cap_sst, (size_t)Sst_pad * 512, 64 * 512);

        float* d_text     = sb.d_text;
        float* d_untag    = has_untagged ? sb.d_untag : nullptr;
        float* d_voice    = sb.d_voice;
        float* d_style    = sb.d_style;
        float* d_pref     = sb.d_pref;
        float* d_vvec     = sb.d_vvec;
        float* d_svec     = sb.d_svec;
        int32_t* d_pref_pos = sb.d_pref_pos;

        // Guard stream drain before local token vectors (text_ids, untag_ids, voice_ids, style_ids) unwind on exception!
        struct EncDrainGuard {
            hipStream_t st;
            bool active = true;
            ~EncDrainGuard() { if (active) (void)hipStreamSynchronize(st); }
        } enc_drain{stream, true};

        // 16-slot short-text LRU lookup (<= 32 tokens, < 2 MiB total VRAM!)
        int text_hit_slot = -1;
        int commit_text_slot = -1;
        bool commit_text_untag = false;
        const bool text_cacheable = (St_act <= SynthBuffers::TEXT_CACHE_MAX_TOKENS);
        if (text_cacheable) {
            for (int ti = 0; ti < SynthBuffers::TEXT_CACHE_SLOTS; ++ti) {
                const auto& sl = sb.text_lru[ti];
                if (sl.d_text && sl.lora_gen == lora.patch_generation && sl.norm_text == norm_text &&
                    (!has_untagged || (sl.has_untagged && sl.d_untag != nullptr))) {
                    text_hit_slot = ti;
                    break;
                }
            }
        }

        if (text_hit_slot >= 0) {
            sb.text_lru[text_hit_slot].last_use = ++sb.text_lru_clock;
            d_text = sb.text_lru[text_hit_slot].d_text;
            if (has_untagged) d_untag = sb.text_lru[text_hit_slot].d_untag;
        } else {
            if (St_raw < St_pad) {
                HIP_CHECK(hipMemsetAsync(d_text + (size_t)St_raw * 512, 0, (size_t)(St_pad - St_raw) * 512 * sizeof(float), stream));
            }
            if (d_untag && Su_raw < St_pad) {
                HIP_CHECK(hipMemsetAsync(d_untag + (size_t)Su_raw * 512, 0, (size_t)(St_pad - Su_raw) * 512 * sizeof(float), stream));
            }
            if (has_untagged && text_mb.tok_emb->is_host) {
                encode_pair_cpu(text_mb, text_proj, text_proj, text_ids, untag_ids, d_text, d_untag);
            } else {
                encode_text_seq(text_mb, text_proj, text_ids, true, d_text);
                if (has_untagged) encode_text_seq(text_mb, text_proj, untag_ids, true, d_untag);
            }
            if (text_cacheable) {
                int victim = 0;
                uint64_t best_lu = UINT64_MAX;
                for (int ti = 0; ti < SynthBuffers::TEXT_CACHE_SLOTS; ++ti) {
                    const auto& sl = sb.text_lru[ti];
                    if (sl.norm_text.empty() || sl.lora_gen != lora.patch_generation) { victim = ti; break; }
                    if (sl.last_use < best_lu) { best_lu = sl.last_use; victim = ti; }
                }
                auto& dst_slot = sb.text_lru[victim];
                dst_slot.norm_text.clear();
                dst_slot.has_untagged = false;
                dst_slot.lora_gen = UINT64_MAX;
                bool ok_alloc = true;
                if (!dst_slot.d_text) {
                    if (sb.text_lru_bytes + SynthBuffers::TEXT_CACHE_BUF_BYTES <= SynthBuffers::TEXT_CACHE_MAX_BYTES) {
                        HIP_CHECK(hipMalloc(&dst_slot.d_text, SynthBuffers::TEXT_CACHE_BUF_BYTES));
                        sb.text_lru_bytes += SynthBuffers::TEXT_CACHE_BUF_BYTES;
                    } else {
                        ok_alloc = false;
                    }
                }
                if (ok_alloc) {
                    const size_t copy_bytes = (size_t)St_pad * 512u * sizeof(float);
                    HIP_CHECK(hipMemcpyAsync(dst_slot.d_text, d_text, copy_bytes, hipMemcpyDeviceToDevice, stream));
                    if (copy_bytes < SynthBuffers::TEXT_CACHE_BUF_BYTES) {
                        HIP_CHECK(hipMemsetAsync(reinterpret_cast<uint8_t*>(dst_slot.d_text) + copy_bytes, 0,
                                                 SynthBuffers::TEXT_CACHE_BUF_BYTES - copy_bytes, stream));
                    }
                    bool want_u = has_untagged;
                    if (want_u && !dst_slot.d_untag) {
                        if (sb.text_lru_bytes + SynthBuffers::TEXT_CACHE_BUF_BYTES <= SynthBuffers::TEXT_CACHE_MAX_BYTES) {
                            HIP_CHECK(hipMalloc(&dst_slot.d_untag, SynthBuffers::TEXT_CACHE_BUF_BYTES));
                            sb.text_lru_bytes += SynthBuffers::TEXT_CACHE_BUF_BYTES;
                        } else {
                            want_u = false;
                        }
                    }
                    if (want_u && dst_slot.d_untag) {
                        HIP_CHECK(hipMemcpyAsync(dst_slot.d_untag, d_untag, copy_bytes, hipMemcpyDeviceToDevice, stream));
                        if (copy_bytes < SynthBuffers::TEXT_CACHE_BUF_BYTES) {
                            HIP_CHECK(hipMemsetAsync(reinterpret_cast<uint8_t*>(dst_slot.d_untag) + copy_bytes, 0,
                                                     SynthBuffers::TEXT_CACHE_BUF_BYTES - copy_bytes, stream));
                        }
                        commit_text_untag = true;
                    }
                    commit_text_slot = victim;
                }
            }
        }

        // Batched cap_mb ({Sv, Sst}) when BOTH voice_caption and style_caption are present and style missed cache!
        if (Sv_raw < Sv_pad) {
            HIP_CHECK(hipMemsetAsync(d_voice + (size_t)Sv_raw * 512, 0, (size_t)(Sv_pad - Sv_raw) * 512 * sizeof(float), stream));
        }
        const bool batch_cap_cpu =
            has_voice_cap && has_style_cap && (style_hit_slot < 0) && cap_mb.tok_emb->is_host;
        if (batch_cap_cpu) {
            if (Sst_raw < Sst_pad) {
                HIP_CHECK(hipMemsetAsync(d_style + (size_t)Sst_raw * 512, 0, (size_t)(Sst_pad - Sst_raw) * 512 * sizeof(float), stream));
            }
            encode_pair_cpu(cap_mb, voice_proj, style_proj, voice_ids, style_ids, d_voice, d_style);
        } else {
            encode_text_seq(cap_mb, voice_proj, voice_ids, has_voice_cap, d_voice);
        }

        int commit_style_slot = -1;
        if (style_hit_slot >= 0) {
            sb.style_lru[style_hit_slot].last_use = ++sb.style_lru_clock;
            d_style = sb.style_lru[style_hit_slot].d_style;
            d_svec  = sb.style_lru[style_hit_slot].d_svec;
        } else {
            if (!batch_cap_cpu) {
                if (Sst_raw < Sst_pad) {
                    HIP_CHECK(hipMemsetAsync(d_style + (size_t)Sst_raw * 512, 0, (size_t)(Sst_pad - Sst_raw) * 512 * sizeof(float), stream));
                }
                encode_text_seq(cap_mb, style_proj, style_ids, has_style_cap, d_style);
            }
            if (has_style_cap) {
                HIP_CHECK(hipMemsetAsync(d_mask_buf, 1, (size_t)Sst_raw, stream));
                ird_masked_mean_vec_kernel<<<2, 256, 0, stream>>>(d_style, d_mask_buf, d_svec, Sst_raw, 512);
                // Select an empty/stale slot or the least-recently-used slot in our 8-entry LRU cache
                int victim = 0;
                uint64_t best_lu = UINT64_MAX;
                for (int si = 0; si < SynthBuffers::STYLE_CACHE_SLOTS; ++si) {
                    const auto& sl = sb.style_lru[si];
                    if (sl.ids.empty() || sl.lora_gen != lora.patch_generation) { victim = si; break; }
                    if (sl.last_use < best_lu) { best_lu = sl.last_use; victim = si; }
                }
                auto& dst_slot = sb.style_lru[victim];
                // Invalidate victim metadata BEFORE reallocating/overwriting cached GPU buffers!
                dst_slot.text.clear();
                dst_slot.ids.clear();
                dst_slot.lora_gen = UINT64_MAX;
                SynthBuffers::ensure_arr(dst_slot.d_style, dst_slot.cap_sst, (size_t)Sst_pad * 512, 64 * 512);
                if (!dst_slot.d_svec) HIP_CHECK(hipMalloc(&dst_slot.d_svec, 512 * sizeof(float)));
                HIP_CHECK(hipMemcpyAsync(dst_slot.d_style, d_style, (size_t)Sst_pad * 512 * sizeof(float), hipMemcpyDeviceToDevice, stream));
                HIP_CHECK(hipMemcpyAsync(dst_slot.d_svec,  d_svec,  512 * sizeof(float), hipMemcpyDeviceToDevice, stream));
                commit_style_slot = victim;
            } else {
                HIP_CHECK(hipMemsetAsync(d_svec, 0, 512 * sizeof(float), stream));
            }
        }

        if (has_voice_cap) {
            HIP_CHECK(hipMemsetAsync(d_mask_buf, 1, (size_t)Sv_raw, stream));
            ird_masked_mean_vec_kernel<<<2, 256, 0, stream>>>(d_voice, d_mask_buf, d_vvec, Sv_raw, 512);
        } else {
            HIP_CHECK(hipMemsetAsync(d_vvec, 0, 512 * sizeof(float), stream));
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        enc_drain.active = false;
        if (commit_text_slot >= 0) {
            auto& sl = sb.text_lru[commit_text_slot];
            sl.norm_text    = norm_text;
            sl.has_untagged = commit_text_untag;
            sl.lora_gen     = lora.patch_generation;
            sl.last_use     = ++sb.text_lru_clock;
        }
        if (commit_style_slot >= 0) {
            auto& sl = sb.style_lru[commit_style_slot];
            sl.text     = p.style_caption;
            sl.ids      = style_ids;
            sl.lora_gen = lora.patch_generation;
            sl.last_use = ++sb.style_lru_clock;
        }
        tm.enc_ms = ms_since(t_enc0);
        if (cancel_check && cancel_check()) {
            shrink_ws_to_base();
            return;
        }

        // 3. Duration prediction
        auto t_dur0 = Clock::now();
        int total_frames = 0;
        if (p.seconds > 0.0f) {
            total_frames = std::max(25, std::min(1500, (int)std::llround(p.seconds * 25.0f)));
        } else {
            size_t dur_ws = (size_t)St_raw * 1024 * 6 + 16384;
            ensure_ws(dur_ws);
            float pred_f = dur_pred.predict_frames(
                blas, text_ids, d_text,
                has_spk ? spk->d_state : nullptr,
                d_vvec, d_svec, d_ws);
            pred_f *= p.duration_scale;
            int max_f = std::min(1500, std::max(25, (int)std::llround(p.max_seconds * 25.0f)));
            total_frames = std::max(25, std::min(max_f, (int)std::llround(pred_f)));
        }
        tm.frames = total_frames;
        tm.dur_ms = ms_since(t_dur0);
        if (cancel_check && cancel_check()) {
            shrink_ws_to_base();
            return;
        }

        // 4. Turbo RF-DiT / MeanFlow Sampling (4-Frame Fine Bucketing + 16-Slot Persistent Cross-Request HIP Graph LRU!)
        auto t_dit0 = Clock::now();
        int S_raw = total_frames;
        int S_pad = bucket4(S_raw);
        int num_steps = std::max(1, p.num_steps);
        const float* d_spk_use = has_spk ? spk->d_state : sb.d_spk_zero;
        const bool spk_scale_enabled = (p.speaker_kv_scale > 0.0f && has_spk);

        int max_ctx = std::max({St_pad, Ss, Sv_pad, Sst_pad, Sp});
        int max_B = dit.is_meanflow ? 1 : 5;
        int K_tot = S_pad + St_pad + Ss + Sv_pad + Sst_pad + Sp;

        // 4a. Prebuild ALL num_steps schedules, masks, flags, scales on CPU FIRST so we know exact peak_B!
        std::vector<float> t_sched(num_steps + 1), h_t(num_steps), h_dt(num_steps), h_mf_dt(num_steps), h_spk_sc(num_steps, 1.0f);
        for (int i = 0; i <= num_steps; ++i) {
            double u = (double)i / (double)num_steps;
            if (p.sway_schedule) {
                u = u + (double)p.sway_coeff * (std::cos(0.5 * 3.14159265358979323846 * u) + u - 1.0);
                u = std::max(0.0, std::min(1.0, u));
            }
            t_sched[i] = (float)((1.0 - u) * 0.999);
        }
        for (int i = 0; i < num_steps; ++i) {
            h_t[i]     = t_sched[i];
            h_dt[i]    = t_sched[i + 1] - t_sched[i];
            h_mf_dt[i] = t_sched[i] - t_sched[i + 1];
            if (p.speaker_kv_scale > 0.0f && has_spk && h_t[i] >= p.speaker_kv_min_t) {
                h_spk_sc[i] = p.speaker_kv_scale;
            }
        }

        // Padded positions in [S_raw..S_pad), [St_raw..St_pad), [Sv_raw..Sv_pad), [Sst_raw..Sst_pad) are masked to 0
        // so FlashAttention mask-skips them -> 100% mathematically equivalent to unpadded lengths!
        std::vector<uint8_t> base_km(K_tot, 0);
        for (int k = 0; k < S_raw; ++k) base_km[k] = 1;
        for (int k = 0; k < St_raw; ++k) base_km[S_pad + k] = 1;
        if (has_spk) for (int k = 0; k < Ss; ++k) base_km[S_pad + St_pad + k] = 1;
        if (has_voice_cap) for (int k = 0; k < Sv_raw; ++k) base_km[S_pad + St_pad + Ss + k] = 1;
        if (has_style_cap) for (int k = 0; k < Sst_raw; ++k) base_km[S_pad + St_pad + Ss + Sv_pad + k] = 1;

        float tag_start = std::max(p.cfg_min_t_tag, p.cfg_min_t);
        std::vector<uint8_t> h_km_all((size_t)num_steps * max_B * K_tot, 0);
        std::vector<uint8_t> h_uu_all((size_t)num_steps * max_B, 0);
        std::vector<float>   h_sc_all((size_t)num_steps * max_B, 0.0f);
        std::vector<int>     step_beff(num_steps, 1);
        int peak_B = 1;

        for (int step = 0; step < num_steps; ++step) {
            float t = h_t[step];
            int B_eff = 0;
            auto push_b = [&](const std::vector<uint8_t>& km, uint8_t uu, float sc) {
                std::memcpy(h_km_all.data() + ((size_t)step * max_B + B_eff) * K_tot, km.data(), K_tot);
                h_uu_all[(size_t)step * max_B + B_eff] = uu;
                h_sc_all[(size_t)step * max_B + B_eff] = sc;
                ++B_eff;
            };
            push_b(base_km, 0, 1.0f);
            if (!dit.is_meanflow) {
                if (text_scale > 0.0f && t >= p.cfg_min_t && t <= p.cfg_max_t) {
                    auto km = base_km; std::fill(km.begin() + S_pad, km.begin() + S_pad + St_pad, 0);
                    push_b(km, 0, text_scale);
                }
                if (has_spk && p.cfg_scale_speaker > 0.0f && t >= p.cfg_min_t && t <= p.cfg_max_t) {
                    auto km = base_km; std::fill(km.begin() + S_pad + St_pad, km.begin() + S_pad + St_pad + Ss, 0);
                    push_b(km, 0, p.cfg_scale_speaker);
                }
                if (has_voice_cap && p.cfg_scale_voice > 0.0f && t >= p.cfg_min_t_voice && t <= p.cfg_max_t) {
                    auto km = base_km; std::fill(km.begin() + S_pad + St_pad + Ss, km.begin() + S_pad + St_pad + Ss + Sv_pad, 0);
                    push_b(km, 0, p.cfg_scale_voice);
                }
                if (has_style_cap && p.cfg_scale_style > 0.0f && t >= p.cfg_min_t_style && t <= p.cfg_max_t) {
                    auto km = base_km; std::fill(km.begin() + S_pad + St_pad + Ss + Sv_pad, km.begin() + S_pad + St_pad + Ss + Sv_pad + Sst_pad, 0);
                    push_b(km, 0, p.cfg_scale_style);
                }
                if (has_untagged) {
                    float tag_t  = (t >= tag_start   && t <= p.cfg_max_t) ? p.cfg_scale_tag : 0.0f;
                    float text_t = (t >= p.cfg_min_t && t <= p.cfg_max_t) ? text_scale : 0.0f;
                    float tag_coef = tag_t - text_t;
                    if (std::fabs(tag_coef) > 1e-7f) {
                        auto km = base_km;
                        std::fill(km.begin() + S_pad, km.begin() + S_pad + St_pad, 0);
                        for (int k = 0; k < Su_raw; ++k) km[S_pad + k] = 1;
                        push_b(km, 1, tag_coef);
                    }
                }
            }
            step_beff[step] = B_eff;
            if (B_eff > peak_B) peak_B = B_eff;
        }

        // Exact overlaid workspace sized from actual peak_B & S_pad
        size_t dit_ws_need = RfDitRunner::workspace_floats(peak_B, S_pad, K_tot, num_steps, max_ctx);
        ensure_ws(dit_ws_need);
        // Pre-grow BLAS FP16 scratch for peak_B BEFORE any HIP Graph capture when EITHER out_w OR in_w is F16!
        size_t need_f16_scratch = 0;
        if (dit.out_w && dit.out_w->is_f16())
            need_f16_scratch = std::max(need_f16_scratch, (size_t)peak_B * (size_t)S_pad * RfDitRunner::DIM);
        if (dit.in_w && dit.in_w->is_f16())
            need_f16_scratch = std::max(need_f16_scratch, (size_t)peak_B * (size_t)S_pad * RfDitRunner::LAT_DIM);
        if (need_f16_scratch > 0) {
            blas.ensure_f16(need_f16_scratch);
        }

        // 4b. Precompute ContextKV once in head-major FP16 (never mutated in-place; speaker_kv_scale passed safely!)
        const bool do_prof = (std::getenv("IRD_PROF") != nullptr);
        auto tp0 = Clock::now();
        RfDitRunner::LayerCtxPtrs16 ctx_ptrs[RfDitRunner::N_LAYERS];
        dit.project_context(blas, d_text, St_pad, d_untag, d_spk_use, Ss, d_voice, Sv_pad, d_style, Sst_pad, d_pref, Sp, d_pref_pos, d_ws, ctx_ptrs);
        if (do_prof) { HIP_CHECK(hipStreamSynchronize(stream)); std::fprintf(stderr, "[PROF] project_context=%.1fms\n", ms_since(tp0)); }

        // Initial Gaussian noise (strictly n_lat_raw floats generated for exact RNG/gold parity, zero-padded to n_lat_pad!)
        size_t n_lat_raw = (size_t)S_raw * 32;
        size_t n_lat_pad = (size_t)S_pad * 32;
        std::vector<float> h_x(n_lat_pad, 0.0f);
        if (external_init_noise) {
            std::memcpy(h_x.data(), external_init_noise, n_lat_raw * sizeof(float));
        } else {
            std::mt19937_64 rng((uint64_t)p.seed);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (size_t i = 0; i < n_lat_raw; ++i) h_x[i] = nd(rng);
        }
        if (p.truncation_factor > 0.0f) {
            for (size_t i = 0; i < n_lat_raw; ++i) h_x[i] *= p.truncation_factor;
        }

        // Ensure persistent step buffers transactionally (zero per-request hipMalloc/hipFree!)
        if (n_lat_pad > sb.cap_lat || sb.d_xt == nullptr || sb.d_xin == nullptr || sb.d_vout == nullptr) {
            size_t new_lat = std::max(n_lat_pad, (size_t)512 * 32);
            dit_graphs.clear(stream);
            sb.cap_lat = 0;
            size_t c1 = 0, c2 = 0, c3 = 0;
            SynthBuffers::ensure_arr(sb.d_xt,   c1, new_lat,     new_lat);
            SynthBuffers::ensure_arr(sb.d_xin,  c2, new_lat * 5, new_lat * 5);
            SynthBuffers::ensure_arr(sb.d_vout, c3, new_lat * 5, new_lat * 5);
            sb.cap_lat = new_lat;
        }
        if ((size_t)num_steps > sb.cap_steps || sb.d_t_all == nullptr || sb.d_dt_all == nullptr ||
            sb.d_mf_dt_all == nullptr || sb.d_sc_all == nullptr || sb.d_uu_all == nullptr || sb.d_spk_sc_all == nullptr) {
            size_t new_st = std::max((size_t)num_steps, (size_t)40);
            dit_graphs.clear(stream);
            sb.cap_steps = 0;
            size_t c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0;
            SynthBuffers::ensure_arr(sb.d_t_all,      c1, new_st,     new_st);
            SynthBuffers::ensure_arr(sb.d_dt_all,     c2, new_st,     new_st);
            SynthBuffers::ensure_arr(sb.d_mf_dt_all,  c3, new_st,     new_st);
            SynthBuffers::ensure_arr(sb.d_sc_all,     c4, new_st * 5, new_st * 5);
            SynthBuffers::ensure_arr(sb.d_uu_all,     c5, new_st * 5, new_st * 5);
            SynthBuffers::ensure_arr(sb.d_spk_sc_all, c6, new_st,     new_st);
            sb.cap_steps = new_st;
        }
        if (h_km_all.size() > sb.cap_km || sb.d_km_all == nullptr) {
            dit_graphs.clear(stream);
            SynthBuffers::ensure_arr(sb.d_km_all, sb.cap_km, h_km_all.size(), 256 * 1024);
        }

        float* d_xt         = sb.d_xt;
        float* d_xin        = sb.d_xin;
        float* d_vout       = sb.d_vout;
        float* d_t_all      = sb.d_t_all;
        float* d_dt_all     = sb.d_dt_all;
        float* d_mf_dt_all  = sb.d_mf_dt_all;
        float* d_sc_all     = sb.d_sc_all;
        float* d_spk_sc_all = sb.d_spk_sc_all;
        uint8_t* d_km_all   = sb.d_km_all;
        uint8_t* d_uu_all   = sb.d_uu_all;
        int32_t* d_step     = sb.d_step;

        // Exception/cancel-safe stream drain BEFORE local host schedule vectors unwind!
        struct OdeDrainGuard {
            hipStream_t st;
            bool active = true;
            ~OdeDrainGuard() { if (active) (void)hipStreamSynchronize(st); }
        } ode_drain{stream, true};

        HIP_CHECK(hipMemcpyAsync(d_xt,         h_x.data(),      n_lat_pad * sizeof(float),    hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_t_all,      h_t.data(),      num_steps * sizeof(float),    hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_dt_all,     h_dt.data(),     num_steps * sizeof(float),    hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_mf_dt_all,  h_mf_dt.data(),  num_steps * sizeof(float),    hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_sc_all,     h_sc_all.data(), h_sc_all.size() * 4,          hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_spk_sc_all, h_spk_sc.data(), num_steps * sizeof(float),    hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_km_all,     h_km_all.data(), h_km_all.size(),              hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_uu_all,     h_uu_all.data(), h_uu_all.size(),              hipMemcpyHostToDevice, stream));

        // 4c. Precompute ALL steps' AdaLN table in ONE batched pass (<1.5ms!)
        auto tp1 = Clock::now();
        dit.precompute_adaln_table(blas, d_t_all, d_mf_dt_all, num_steps, d_ws);
        if (do_prof) { HIP_CHECK(hipStreamSynchronize(stream)); std::fprintf(stderr, "[PROF] adaln=%.1fms\n", ms_since(tp1)); }

        // Snapshot exact live GPU pointers & purge any stale graph entries before ODE loop!
        const DitGraphPtrs cur_ptrs{
            d_xt, d_xin, d_vout, d_step, d_ws,
            dit.d_adaln_table, dit.d_ctx_kv16, d_uu_all, d_km_all,
            d_sc_all, d_t_all, d_dt_all, d_spk_sc_all, blas.d_f16_scratch
        };
        dit_graphs.purge_stale_ptrs(cur_ptrs, stream);

        uint32_t rk_bits = 0, rs_bits = 0;
        std::memcpy(&rk_bits, &p.rescale_k, sizeof(uint32_t));
        std::memcpy(&rs_bits, &p.rescale_sigma, sizeof(uint32_t));

        // 4d. Execute ODE with Persistent Cross-Request 1-Step GPU-Indexed HIP Graph LRU!
        const float* d_spk_sc_pass = spk_scale_enabled ? d_spk_sc_all : nullptr;
        auto emit_one_step = [&](int B_eff) {
            if (B_eff == 1) {
                dit.velocity_packed_step(blas, d_xt, d_step, max_B, 1, S_pad, St_pad, Ss, Sv_pad, Sst_pad, Sp,
                                         ctx_ptrs, d_uu_all, d_km_all, d_vout, d_ws, d_spk_sc_pass);
            } else {
                size_t tot_r = (size_t)B_eff * n_lat_pad;
                ird_repeat_batch_kernel<<<(int)((tot_r + 255) / 256), 256, 0, stream>>>(d_xt, d_xin, B_eff, S_pad, 32);
                dit.velocity_packed_step(blas, d_xin, d_step, max_B, B_eff, S_pad, St_pad, Ss, Sv_pad, Sst_pad, Sp,
                                         ctx_ptrs, d_uu_all, d_km_all, d_vout, d_ws, d_spk_sc_pass);
            }
            ird_cfg_euler_step_indexed_kernel<<<(int)((n_lat_pad + 255) / 256), 256, 0, stream>>>(
                d_vout, d_sc_all, d_t_all, d_dt_all, d_step, max_B, d_xt, B_eff, (int)n_lat_pad,
                p.rescale_k, p.rescale_sigma);
            ird_inc_step_idx_kernel<<<1, 1, 0, stream>>>(d_step);
            HIP_CHECK(hipGetLastError());
        };

        // Pre-populate hipBLASLt heuristic plans on CPU for every active B_eff so Step 0 captures HIP Graph directly!
        int total_b_occ[6] = {0, 0, 0, 0, 0, 0};
        for (int b_val : step_beff) {
            if (b_val >= 1 && b_val <= 5) total_b_occ[b_val]++;
        }
        for (int b_val = 1; b_val <= 5; ++b_val) {
            if (total_b_occ[b_val] > 0) dit.prewarm_lt_plans(blas, b_val, S_pad);
        }

        // Initialize GPU step counter to 0 ONCE before ODE loop; every step increments *d_step inside the Graph!
        ird_set_step_idx_kernel<<<1, 1, 0, stream>>>(d_step, 0);
        HIP_CHECK(hipGetLastError());

        int cap_fail_cnt[6] = {0, 0, 0, 0, 0, 0};
        double prof_eager = 0, prof_cap = 0, prof_launch = 0;
        int cnt_b[6] = {0,0,0,0,0,0};
        for (int step = 0; step < num_steps; ++step) {
            if (cancel_check && (step & 3) == 0 && cancel_check()) {
                (void)hipStreamSynchronize(stream);
                ode_drain.active = false;
                shrink_ws_to_base();
                return;
            }
            int B_eff = step_beff[step];
            if (B_eff >= 0 && B_eff <= 5) cnt_b[B_eff]++;
            auto ts0 = Clock::now();

            DitGraphKey gkey{B_eff, max_B, S_pad, St_pad, Ss, Sv_pad, Sst_pad, Sp, (d_untag != nullptr), spk_scale_enabled, rk_bits, rs_bits};
            hipGraphExec_t cached_ge = (B_eff >= 1 && B_eff <= 5) ? dit_graphs.find(gkey, cur_ptrs) : nullptr;
            const bool allow_cap = (B_eff >= 1 && B_eff <= 5) && (total_b_occ[B_eff] >= 2) && (cap_fail_cnt[B_eff] < 2);
            if (cached_ge != nullptr) {
                HIP_CHECK(hipGraphLaunch(cached_ge, stream));
                if (do_prof) { HIP_CHECK(hipStreamSynchronize(stream)); prof_launch += ms_since(ts0); }
            } else if (!allow_cap) {
                emit_one_step(B_eff);
                if (do_prof) { HIP_CHECK(hipStreamSynchronize(stream)); prof_eager += ms_since(ts0); }
            } else {
                bool captured_ok = false;
                hipGraph_t g = nullptr;
                hipGraphExec_t ge = nullptr;
                if (hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                    struct CaptureAbortGuard {
                        hipStream_t st;
                        bool active = true;
                        ~CaptureAbortGuard() {
                            if (active) {
                                hipGraph_t discarded = nullptr;
                                (void)hipStreamEndCapture(st, &discarded);
                                if (discarded) (void)hipGraphDestroy(discarded);
                            }
                        }
                    } cap_guard{stream, true};
                    try {
                        emit_one_step(B_eff);
                        hipError_t end_err = hipStreamEndCapture(stream, &g);
                        cap_guard.active = false;
                        if (end_err == hipSuccess && g != nullptr) {
                            if (hipGraphInstantiate(&ge, g, nullptr, nullptr, 0) == hipSuccess && ge != nullptr) {
                                dit_graphs.insert(gkey, cur_ptrs, ge, stream);
                                captured_ok = true;
                            }
                            (void)hipGraphDestroy(g);
                            g = nullptr;
                        } else if (g) {
                            (void)hipGraphDestroy(g);
                            g = nullptr;
                        }
                    } catch (const std::runtime_error&) {
                        // Capture-only failure (e.g. lazy module load during stream capture); fall back to eager cleanly
                    }
                }
                if (captured_ok) {
                    HIP_CHECK(hipGraphLaunch(ge, stream));
                    if (do_prof) { HIP_CHECK(hipStreamSynchronize(stream)); prof_cap += ms_since(ts0); }
                } else {
                    cap_fail_cnt[B_eff]++;
                    // Re-sync exact step index before eager fallback in case capture failed partway
                    ird_set_step_idx_kernel<<<1, 1, 0, stream>>>(d_step, step);
                    emit_one_step(B_eff);
                    if (do_prof) { HIP_CHECK(hipStreamSynchronize(stream)); prof_eager += ms_since(ts0); }
                }
            }
        }

        // Read back ONLY the unpadded S_raw frames!
        HIP_CHECK(hipMemcpyAsync(h_x.data(), d_xt, n_lat_raw * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        ode_drain.active = false;
        h_x.resize(n_lat_raw);
        tm.dit_ms = ms_since(t_dit0);
        if (do_prof) {
            std::fprintf(stderr, "[PROF] B_eff counts=[1:%d, 2:%d, 3:%d, 4:%d, 5:%d] eager=%.1fms cap+1st=%.1fms launches=%.1fms\n",
                         cnt_b[1], cnt_b[2], cnt_b[3], cnt_b[4], cnt_b[5], prof_eager, prof_cap, prof_launch);
        }

        if (out_latents_raw) *out_latents_raw = h_x;
        if (cancel_check && cancel_check()) {
            shrink_ws_to_base();
            return;
        }

        // 5. Backward tail trimming + 5 ms cosine fade-out + Streaming DACVAE 48 kHz FP32 decode (bit-exact PAD=10!)
        auto t_dec0 = Clock::now();
        int dec_frames = S_raw;
        bool was_trimmed = false;
        if (p.trim_tail) {
            int cut = RfDitRunner::find_flattening_point(
                h_x.data(), S_raw, 32, p.tail_window_size, p.tail_std_threshold, p.tail_mean_threshold);
            dec_frames = std::max(1, cut);
            was_trimmed = (dec_frames < S_raw);
        }
        tm.trimmed_frames = dec_frames;
        size_t total_samples = (size_t)dec_frames * DacvaeRunner::HOP_LENGTH;
        tm.audio_sec = (double)total_samples / 48000.0;

        on_header(total_samples, DacvaeRunner::SAMPLE_RATE);
        ensure_ws(DacvaeRunner::decode_ws_floats(dec_frames));
        size_t emitted_samples = 0;
        constexpr size_t TAIL_FADE_SAMPLES = 240; // 5 ms @ 48 kHz
        const size_t fade_start = (total_samples > TAIL_FADE_SAMPLES) ? (total_samples - TAIL_FADE_SAMPLES) : 0;
        std::vector<float> fade_buf;
        dacvae.decode_latent_streaming(blas, h_x.data(), dec_frames, first_chunk_lat,
            [&](const float* pcm, size_t n_samp, int chunk_idx) -> bool {
                if (cancel_check && cancel_check()) return false;
                if (chunk_idx == 0) {
                    tm.ttfa_ms = ms_since(t_all0);
                }
                const float* emit_ptr = pcm;
                if (was_trimmed && emitted_samples + n_samp > fade_start) {
                    fade_buf.assign(pcm, pcm + n_samp);
                    RfDitRunner::apply_tail_cosine_fade(fade_buf.data(), n_samp, emitted_samples, total_samples, TAIL_FADE_SAMPLES);
                    emit_ptr = fade_buf.data();
                }
                emitted_samples += n_samp;
                return on_chunk(emit_ptr, n_samp, chunk_idx);
            },
            d_ws, ws_floats);
        shrink_ws_to_base();
        tm.dec_ms = ms_since(t_dec0);
        tm.total_ms = ms_since(t_all0);
        if (tm.ttfa_ms <= 0.0) tm.ttfa_ms = tm.total_ms;

        if (timings_out) *timings_out = tm;
    }

    std::vector<float> synthesize(
            const IrdSynthParams& p,
            const std::string& voice_name,
            IrdSynthTimings* timings_out = nullptr,
            const float* external_init_noise = nullptr,
            std::vector<float>* out_latents_raw = nullptr) {
        std::vector<float> wav_out;
        synthesize_streaming(
            p, voice_name, DacvaeRunner::CHUNK_LAT,
            [&](size_t total_samples, int) { wav_out.reserve(total_samples); },
            [&](const float* pcm, size_t n_samp, int) -> bool {
                wav_out.insert(wav_out.end(), pcm, pcm + n_samp);
                return true;
            },
            timings_out, external_init_noise, out_latents_raw);
        return wav_out;
    }

    // Fast startup warmup for --api server: pre-compiles hipBLASLt plans & HIP kernels
    // so the very first real user utterance has ZERO ~440ms cold JIT spike!
    double warmup_api() {
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        // Run steady-clock 2-regime hipBLASLt auto-tune ONCE at boot (uses d_ws -> 0 extra VRAM, 0 ms per request!)
        ensure_ws(BASE_WS_FLOATS);
        blas.tune_dit_gemms(d_ws, ws_floats * sizeof(float));
        IrdSynthParams wp;
        wp.text = "こんにちは。";
        wp.style_caption = "自然な話し方。";
        wp.num_steps = dit.is_meanflow ? 1 : 4;
        wp.seconds = 1.0f; // 25 frames -> warms B_eff=4, B_eff=1, and DACVAE chunk-0
        wp.trim_tail = false;
        wp.seed = 1;
        synthesize_streaming(
            wp, "", DacvaeRunner::FIRST_CHUNK_LAT,
            [](size_t, int) {},
            [](const float*, size_t, int) -> bool { return true; });
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    // ========================================================================
    // Full Module-by-Module Golden Parity Verification against PyTorch FP32!
    // ========================================================================
    static double calc_snr_db(const float* ref, const float* got, size_t n, float& max_abs) {
        double sig = 0.0, err = 0.0;
        max_abs = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            double r = ref[i], g = got[i], d = g - r;
            sig += r * r;
            err += d * d;
            if ((float)std::fabs(d) > max_abs) max_abs = (float)std::fabs(d);
        }
        if (err < 1e-30) return 140.0;
        return 10.0 * std::log10((sig + 1e-30) / err);
    }

    static std::vector<float> load_f32_file(const std::string& p) {
        auto f = ird_open_in(p);
        if (!f) throw std::runtime_error("Missing gold file: " + p);
        f.seekg(0, std::ios::end);
        std::streamoff raw_sz = f.tellg();
        if (raw_sz < 0 || (raw_sz % 4) != 0)
            throw std::runtime_error("Misaligned or invalid gold .f32 file size: " + p);
        size_t sz = (size_t)raw_sz;
        f.seekg(0, std::ios::beg);
        std::vector<float> v(sz / 4);
        if (sz > 0) {
            f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)sz);
            if (!f || (size_t)f.gcount() != sz)
                throw std::runtime_error("Truncated gold .f32 read: " + p);
        }
        return v;
    }

    static std::vector<int32_t> load_i32_file(const std::string& p) {
        auto f = ird_open_in(p);
        if (!f) throw std::runtime_error("Missing gold file: " + p);
        f.seekg(0, std::ios::end);
        std::streamoff raw_sz = f.tellg();
        if (raw_sz < 0 || (raw_sz % 4) != 0)
            throw std::runtime_error("Misaligned or invalid gold .i32 file size: " + p);
        size_t sz = (size_t)raw_sz;
        f.seekg(0, std::ios::beg);
        std::vector<int32_t> v(sz / 4);
        if (sz > 0) {
            f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)sz);
            if (!f || (size_t)f.gcount() != sz)
                throw std::runtime_error("Truncated gold .i32 read: " + p);
        }
        return v;
    }

    int verify_gold(const std::string& gold_dir) {
        int fails = 0;
        auto report = [&](const char* name, double snr, float max_abs, double thresh_db) {
            bool ok = (snr >= thresh_db);
            if (!ok) ++fails;
            std::printf("[GOLD] %-24s | SNR=%6.2f dB | max_abs=%.6f | %s (req >= %.1f dB)\n",
                        name, snr, max_abs, ok ? "PASS" : "FAIL", thresh_db);
        };

        std::printf("[INFO] Fused QKVGate=%d/12 | Fused W13=%d/12\n",
                    (int)std::count_if(std::begin(dit.blocks), std::end(dit.blocks), [](const auto& b){ return b.fused_qkvg_f16; }),
                    (int)std::count_if(std::begin(dit.blocks), std::end(dit.blocks), [](const auto& b){ return b.fused_w13_f16; }));

        auto g_tids = load_i32_file(gold_dir + "/text_ids.i32");
        auto g_uids = load_i32_file(gold_dir + "/untagged_ids.i32");
        auto g_sids = load_i32_file(gold_dir + "/style_ids.i32");
        std::string raw_text = "[soft breathy giggle]\xE3\x81\xB5\xE3\x81\xB5\xE3\x81\xA3\xE3\x80\x81\xE3\x82\x82\xE3\x81\x86\xE3\x80\x81\xE3\x81\x9D\xE3\x82\x93\xE3\x81\xAA\xE7\x9C\x9F\xE9\x9D\xA2\xE7\x9B\xAE\xE3\x81\xAA\xE9\xA1\x94\xE3\x82\x92\xE3\x81\x97\xE3\x81\xA6\xE3\x81\xA9\xE3\x81\x86\xE3\x81\x97\xE3\x81\x9F\xE3\x81\xAE\xEF\xBC\x9F[brief pause]<whisper>\xE3\x81\x93\xE3\x81\x93\xE3\x81\xA0\xE3\x81\x91\xE3\x81\xAE\xE7\xA7\x98\xE5\xAF\x86\xE3\x81\xAA\xE3\x82\x93\xE3\x81\xA0\xE3\x81\x91\xE3\x81\xA9\xE2\x80\xA6\xE2\x80\xA6\xE7\xA7\x81\xE3\x80\x81\xE3\x81\x82\xE3\x81\xAA\xE3\x81\x9F\xE3\x81\xAE\xE3\x81\x93\xE3\x81\xA8\xE3\x81\x8C\xE3\x81\x99\xE3\x81\x94\xE3\x81\x8F\xE5\xA5\xBD\xE3\x81\x8D\xE3\x81\xAA\xE3\x81\xAE\xE3\x80\x82</whisper>";
        std::string style_cap = "\xE5\xB0\x91\xE3\x81\x97\xE3\x81\x8B\xE3\x82\x89\xE3\x81\x8B\xE3\x81\x86\xE3\x82\x88\xE3\x81\x86\xE3\x81\xAA\xE5\x84\xAA\xE3\x81\x97\xE3\x81\x84\xE5\x8F\xA3\xE8\xAA\xBF\xE3\x81\x8B\xE3\x82\x89\xE3\x80\x81\xE5\xBE\x8C\xE5\x8D\x8A\xE3\x81\xAF\xE8\x80\xB3\xE5\x85\x83\xE3\x81\xA7\xE3\x81\x95\xE3\x81\x95\xE3\x82\x84\xE3\x81\x8F\xE3\x82\x88\xE3\x81\x86\xE3\x81\xAB\xE9\x9D\x99\xE3\x81\x8B\xE3\x81\xA7\xE8\xA6\xAA\xE5\xAF\x86\xE3\x81\xAB\xE3\x80\x82";
        std::string norm_text = ird_tok::normalize_text(raw_text, true);
        std::string untag_str;
        ird_tok::tag_dropout_text(norm_text, untag_str);
        auto my_tids = tokenizer.encode(norm_text, true);
        auto my_uids = tokenizer.encode(untag_str, true);
        auto my_sids = tokenizer.encode("Style: " + style_cap, true);
        if (my_tids != g_tids || my_uids != g_uids || my_sids != g_sids) {
            ++fails;
            std::printf("[GOLD] Tokenizer                | FAIL\n");
        } else {
            std::printf("[GOLD] Tokenizer                | EXACT 100%% MATCH (%zu/%zu/%zu tokens) | PASS\n",
                        my_tids.size(), my_uids.size(), my_sids.size());
        }

        auto chk_sz = [](const char* name, size_t got, size_t want) {
            if (got != want)
                throw std::runtime_error(std::string("Gold file element count mismatch for ") + name +
                                         ": got " + std::to_string(got) + ", expected " + std::to_string(want));
        };
        struct DevBuf {
            void* p = nullptr;
            ~DevBuf() { if (p) (void)hipFree(p); }
            float*    f32() const { return reinterpret_cast<float*>(p); }
            int32_t*  i32() const { return reinterpret_cast<int32_t*>(p); }
            uint8_t*  u8()  const { return reinterpret_cast<uint8_t*>(p); }
            void alloc(size_t bytes) {
                if (p) { (void)hipFree(p); p = nullptr; }
                HIP_CHECK(hipMalloc(&p, bytes));
            }
        };

        auto g_ref_wav = load_f32_file(gold_dir + "/ref_wav_48k_norm.f32");
        auto g_ref_lat = load_f32_file(gold_dir + "/ref_latent.f32");
        int T_ref = 0;
        auto my_ref_lat = dacvae.encode_waveform_host(blas, g_ref_wav, T_ref);
        chk_sz("ref_latent.f32", g_ref_lat.size(), my_ref_lat.size());
        float ma = 0.0f;
        report("DACVAE Encode (FP32)", calc_snr_db(g_ref_lat.data(), my_ref_lat.data(), my_ref_lat.size(), ma), ma, 80.0);

        auto g_mb_t = load_f32_file(gold_dir + "/mb_text_raw.f32");
        auto g_mb_s = load_f32_file(gold_dir + "/mb_style_raw.f32");
        auto g_ts   = load_f32_file(gold_dir + "/text_state.f32");
        auto g_ss   = load_f32_file(gold_dir + "/style_state.f32");

        int St = (int)g_tids.size(), Sst = (int)g_sids.size();
        if (St <= 0 || Sst <= 0) throw std::runtime_error("Gold token IDs are empty");
        chk_sz("mb_text_raw.f32",  g_mb_t.size(), (size_t)St  * 768);
        chk_sz("text_state.f32",   g_ts.size(),   (size_t)St  * 512);
        chk_sz("mb_style_raw.f32", g_mb_s.size(), (size_t)Sst * 768);
        chk_sz("style_state.f32",  g_ss.size(),   (size_t)Sst * 512);

        DevBuf b_raw, b_ts, b_ss, b_rlat, b_spk, b_vvec, b_svec;
        b_raw.alloc((size_t)std::max(St, Sst) * 768 * sizeof(float));
        b_ts.alloc((size_t)St  * 512 * sizeof(float));
        b_ss.alloc((size_t)Sst * 512 * sizeof(float));

        encode_text_seq(text_mb, text_proj, g_tids, true, b_ts.f32(), b_raw.f32());
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> my_mb_t((size_t)St * 768), my_ts((size_t)St * 512);
        HIP_CHECK(hipMemcpy(my_mb_t.data(), b_raw.p, my_mb_t.size() * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(my_ts.data(),   b_ts.p,  my_ts.size()   * 4, hipMemcpyDeviceToHost));
        report("ModernBERT Text",    calc_snr_db(g_mb_t.data(), my_mb_t.data(), my_mb_t.size(), ma), ma, 40.0);
        report("Text Projector",     calc_snr_db(g_ts.data(),   my_ts.data(),   my_ts.size(),   ma), ma, 40.0);

        encode_text_seq(cap_mb, style_proj, g_sids, true, b_ss.f32(), b_raw.f32());
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> my_mb_s((size_t)Sst * 768), my_ss((size_t)Sst * 512);
        HIP_CHECK(hipMemcpy(my_mb_s.data(), b_raw.p, my_mb_s.size() * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(my_ss.data(),   b_ss.p,  my_ss.size()   * 4, hipMemcpyDeviceToHost));
        report("ModernBERT Style",   calc_snr_db(g_mb_s.data(), my_mb_s.data(), my_mb_s.size(), ma), ma, 40.0);
        report("Style Projector",    calc_snr_db(g_ss.data(),   my_ss.data(),   my_ss.size(),   ma), ma, 40.0);

        auto g_spk = load_f32_file(gold_dir + "/speaker_state.f32");
        int expected_Ss = (T_ref + 3) / 4 + 1;
        chk_sz("speaker_state.f32", g_spk.size(), (size_t)expected_Ss * 768);
        b_rlat.alloc(g_ref_lat.size() * 4);
        b_spk.alloc(g_spk.size() * 4);
        HIP_CHECK(hipMemcpy(b_rlat.p, g_ref_lat.data(), g_ref_lat.size() * 4, hipMemcpyHostToDevice));
        int Ss = spk_enc.forward(blas, b_rlat.f32(), T_ref, true, b_spk.f32(), d_ws);
        chk_sz("speaker_encoder_out", (size_t)Ss * 768, g_spk.size());
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> my_spk(g_spk.size());
        HIP_CHECK(hipMemcpy(my_spk.data(), b_spk.p, my_spk.size() * 4, hipMemcpyDeviceToHost));
        report("Speaker Encoder", calc_snr_db(g_spk.data(), my_spk.data(), g_spk.size(), ma), ma, 40.0);

        b_vvec.alloc(512 * 4);
        b_svec.alloc(512 * 4);
        HIP_CHECK(hipMemset(b_vvec.p, 0, 512 * 4));
        HIP_CHECK(hipMemset(d_mask_buf, 1, Sst));
        ird_masked_mean_vec_kernel<<<2, 256, 0, stream>>>(b_ss.f32(), d_mask_buf, b_svec.f32(), Sst, 512);
        float pred_f = dur_pred.predict_frames(blas, g_tids, b_ts.f32(), b_spk.f32(), b_vvec.f32(), b_svec.f32(), d_ws);
        int pred_int = (int)std::llround(pred_f);
        bool dur_ok = (std::abs(pred_int - 346) <= 1);
        if (!dur_ok) ++fails;
        std::printf("[GOLD] %-24s | pred=%.3f (round=%d vs gold=346) | %s\n",
                    "Duration Predictor", pred_f, pred_int, dur_ok ? "PASS" : "FAIL");

        auto g_noise = load_f32_file(gold_dir + "/init_noise.f32");
        auto g_v0    = load_f32_file(gold_dir + "/v_step0_cond.f32");
        if (g_noise.empty() || (g_noise.size() % 32) != 0)
            throw std::runtime_error("Gold init_noise.f32 size must be a positive multiple of 32");
        chk_sz("v_step0_cond.f32", g_v0.size(), g_noise.size());
        int S_lat = (int)(g_noise.size() / 32);
        DevBuf b_vc_zero, b_pref, b_ppos, b_x0, b_v0, b_t0, b_s0, b_km, b_uu;
        int Sv = 4, Sp = 1;
        int K_tot = S_lat + St + Ss + Sv + Sst + Sp;
        b_vc_zero.alloc((size_t)Sv * 512 * 4); HIP_CHECK(hipMemset(b_vc_zero.p, 0, (size_t)Sv * 512 * 4));
        b_pref.alloc((size_t)Sp * 768 * 4);    HIP_CHECK(hipMemset(b_pref.p, 0, (size_t)Sp * 768 * 4));
        b_ppos.alloc((size_t)Sp * 4);          HIP_CHECK(hipMemset(b_ppos.p, 0, (size_t)Sp * 4));
        b_x0.alloc(g_noise.size() * 4);
        b_v0.alloc(g_noise.size() * 4);
        b_t0.alloc(4); float t0v = 0.999f; HIP_CHECK(hipMemcpy(b_t0.p, &t0v, 4, hipMemcpyHostToDevice));
        b_s0.alloc(4); HIP_CHECK(hipMemset(b_s0.p, 0, 4));
        b_km.alloc((size_t)K_tot);
        b_uu.alloc(1);
        HIP_CHECK(hipMemcpy(b_x0.p, g_noise.data(), g_noise.size() * 4, hipMemcpyHostToDevice));
        std::vector<uint8_t> km1((size_t)K_tot, 0);
        for (int k = 0; k < S_lat; ++k) km1[k] = 1;
        for (int k = 0; k < St; ++k) km1[S_lat + k] = 1;
        for (int k = 0; k < Ss; ++k) km1[S_lat + St + k] = 1;
        for (int k = 0; k < Sst; ++k) km1[S_lat + St + Ss + Sv + k] = 1;
        HIP_CHECK(hipMemcpy(b_km.p, km1.data(), (size_t)K_tot, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(b_uu.p, 0, 1));

        RfDitRunner::LayerCtxPtrs16 ctx_ptrs[RfDitRunner::N_LAYERS];
        dit.project_context(blas, b_ts.f32(), St, nullptr, b_spk.f32(), Ss,
                            b_vc_zero.f32(), Sv, b_ss.f32(), Sst,
                            b_pref.f32(), Sp, b_ppos.i32(), d_ws, ctx_ptrs);
        dit.precompute_adaln_table(blas, b_t0.f32(), b_t0.f32(), 1, d_ws);
        dit.velocity_packed_step(blas, b_x0.f32(), b_s0.i32(), 1, 1, S_lat, St, Ss, Sv, Sst, Sp,
                                 ctx_ptrs, b_uu.u8(), b_km.u8(), b_v0.f32(), d_ws);
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<float> my_v0(g_v0.size());
        HIP_CHECK(hipMemcpy(my_v0.data(), b_v0.p, my_v0.size() * 4, hipMemcpyDeviceToHost));
        report("RF-DiT Step 0 (cond)", calc_snr_db(g_v0.data(), my_v0.data(), my_v0.size(), ma), ma, 40.0);

        auto& gs = voices["_gold_spk"];
        if (gs.d_state) { (void)hipFree(gs.d_state); gs.d_state = nullptr; }
        gs.num_tokens = Ss;
        gs.h_state = g_spk;
        HIP_CHECK(hipMalloc(&gs.d_state, g_spk.size() * 4));
        HIP_CHECK(hipMemcpy(gs.d_state, g_spk.data(), g_spk.size() * 4, hipMemcpyHostToDevice));

        IrdSynthParams sp;
        sp.text = raw_text;
        sp.style_caption = style_cap;
        sp.seconds = (float)S_lat / 25.0f;
        sp.num_steps = 40;
        sp.trim_tail = false;
        std::vector<float> my_lat40;
        IrdSynthTimings tm{};
        // Run twice: run 0 (cold) + run 1 (warm steady-state!)
        auto my_wav40 = synthesize(sp, "_gold_spk", &tm, g_noise.data(), &my_lat40);
        auto g_lat40 = load_f32_file(gold_dir + "/latents_40.f32");
        chk_sz("latents_40.f32", g_lat40.size(), my_lat40.size());
        report("RF-DiT 40-step CFG", calc_snr_db(g_lat40.data(), my_lat40.data(), my_lat40.size(), ma), ma, 28.0);
        std::printf("[GOLD] Cold Run: tok=%.1fms enc=%.1fms dur=%.1fms dit40=%.1fms dec=%.1fms total=%.1fms (audio=%.2fs, RTF=%.3f)\n",
                    tm.tok_ms, tm.enc_ms, tm.dur_ms, tm.dit_ms, tm.dec_ms, tm.total_ms,
                    tm.audio_sec, (tm.total_ms / 1000.0) / std::max(tm.audio_sec, 1e-6));

        IrdSynthTimings tm_warm{};
        (void)synthesize(sp, "_gold_spk", &tm_warm, g_noise.data(), nullptr);
        std::printf("[GOLD] Warm Run: tok=%.1fms enc=%.1fms dur=%.1fms dit40=%.1fms dec=%.1fms total=%.1fms (audio=%.2fs, RTF=%.3f)\n",
                    tm_warm.tok_ms, tm_warm.enc_ms, tm_warm.dur_ms, tm_warm.dit_ms, tm_warm.dec_ms, tm_warm.total_ms,
                    tm_warm.audio_sec, (tm_warm.total_ms / 1000.0) / std::max(tm_warm.audio_sec, 1e-6));

        auto g_wav = load_f32_file(gold_dir + "/wav_decoded.f32");
        auto my_dec_gold = dacvae.decode_latent_host(blas, g_lat40.data(), S_lat);
        chk_sz("wav_decoded.f32", g_wav.size(), my_dec_gold.size());
        report("DACVAE Decode (FP32)", calc_snr_db(g_wav.data(), my_dec_gold.data(), my_dec_gold.size(), ma), ma, 80.0);

        ird_save_wav_pcm16(gold_dir + "/rdna_hip_gold_e2e.wav", my_wav40.data(), my_wav40.size(), 48000);
        return fails;
    }
};
