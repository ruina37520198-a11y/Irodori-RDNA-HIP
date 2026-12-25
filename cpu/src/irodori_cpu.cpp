// ============================================================================
// irodori_cpu.exe v2.3 — Universal Multi-ISA Pure-CPU Irodori-TTS v5-Small-MF + DualCodec (24k Fast / 48k DACVAE)
//   - ZERO GPU VRAM, ZERO ROCm/CUDA/Python/CRT DLL dependencies!
//   - 5-Tier Runtime CPUID + OS XCR0 Dispatch (AVX512_FULL -> AVX512_VNNI -> AVX2_VNNI -> AVX2_FMA -> SCALAR)
//   - Physical-Core / Intel Hybrid P-Core aware auto-threading (--threads 0)
//   - Full UTF-8 Windows file paths (Chinese/Japanese), 8/16/24/32/32f/64f WAV, dynamic fast24k/dacvae48k switching
//   - Non-blocking OpenAI-compatible HTTP API with 8-slot style/voice & 4-slot speaker LRU caches
// ============================================================================

#include "ird_cpu_dit.hpp"
#include "ird_cpu_encoders.hpp"
#include "ird_cpu_format.hpp"
#include "ird_cpu_http.hpp"
#include "ird_cpu_lfm_decoder.hpp"
#include "ird_cpu_ops.hpp"
#include "ird_cpu_tokenizer.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
  #include <psapi.h>
  #include <shellapi.h>
#endif

using namespace ird_cpu;

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static double get_rss_mib() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (double)pmc.WorkingSetSize / (1024.0 * 1024.0);
    }
#endif
    return 0.0;
}

template <typename T>
static std::vector<T> read_bin(const std::string& path, size_t max_bytes = 64u * 1024u * 1024u) {
    std::ifstream f(utf8_to_fs_path(path), std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open binary file: " + path);
    std::streampos pos = f.tellg();
    if (pos < 0) throw std::runtime_error("Cannot determine binary file size: " + path);
    uint64_t bytes = (uint64_t)pos;
    if (max_bytes > 0 && bytes > (uint64_t)max_bytes) {
        throw std::runtime_error("Binary file exceeds size limit: " + path);
    }
    f.seekg(0);
    std::vector<T> v((size_t)(bytes / sizeof(T)));
    if (!v.empty()) {
        f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(v.size() * sizeof(T)));
        if (!f) throw std::runtime_error("Failed reading binary file: " + path);
    }
    return v;
}

struct ParityMetrics {
    bool   valid   = false;
    double snr_db  = -std::numeric_limits<double>::infinity();
    double max_abs = std::numeric_limits<double>::infinity();
    double cos_sim = 0.0;
};

static ParityMetrics calc_parity(const std::vector<float>& got, const std::vector<float>& ref) {
    ParityMetrics m;
    if (got.empty() || got.size() != ref.size()) return m;
    double sig = 0.0, err = 0.0, dot = 0.0, ng = 0.0, nr = 0.0, mx = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        float gf = got[i], rf = ref[i];
        if (!std::isfinite(gf) || !std::isfinite(rf)) return m;
        double g = (double)gf, r = (double)rf, d = g - r;
        sig += r * r;
        err += d * d;
        dot += g * r;
        ng  += g * g;
        nr  += r * r;
        mx   = std::max(mx, std::abs(d));
    }
    if (!std::isfinite(sig) || !std::isfinite(err) || !std::isfinite(mx)) return m;
    m.valid   = true;
    m.snr_db  = (err > 1e-20) ? (10.0 * std::log10((sig + 1e-20) / err)) : 120.0;
    m.max_abs = mx;
    m.cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    return m;
}

enum class DecoderChoice {
    Fast24k   = 0,
    Dacvae48k = 1,
};

inline const char* decoder_name(DecoderChoice d) {
    return (d == DecoderChoice::Dacvae48k) ? "dacvae48k" : "fast24k";
}

struct SynthResult {
    std::vector<float> wav_out;
    int sample_rate = 24000;
    DecoderChoice used_decoder = DecoderChoice::Fast24k;
    int target_frames = 0;
    int kept_frames = 0;
    double tok_ms = 0, enc_ms = 0, dur_ms = 0, ctx_ms = 0, dit_ms = 0, dec_ms = 0, total_ms = 0;
    float raw_peak = 0.0f;
};

struct CaptionCacheEntry {
    std::string key;
    std::vector<float> state; // [S, 512]
    std::vector<float> mean;  // [512]
    int len = 0;
};

struct SpeakerCacheEntry {
    std::string key;
    std::vector<float> state; // [Ss, 768]
    int len = 0;
};

struct IrodoriCpuEngine {
    CpuOpsCtx ops;
    IcpuModelStore model_store;
    IlfmCodecStore codec_store;
    ird_tok::UnigramTokenizer tokenizer;

    ModernBertCpu text_mb;
    ModernBertCpu cap_mb;
    ConditionProjectorCpu text_proj;
    ConditionProjectorCpu style_proj;
    ConditionProjectorCpu voice_proj;
    bool has_voice_proj = false;
    LatentEncoderCpu spk_enc;
    DurationPredictorCpu dur_pred;
    MeanFlowDitCpu dit;
    LfmFastDecoderCpu lfm_dec;
    DacvaeDecoder48kCpu dac_dec48;
    DacvaeEncoderCpu dac_enc;
    bool has_fast24k = false;
    bool has_dacvae48k = false;
    DecoderChoice default_decoder = DecoderChoice::Fast24k;

    // Speaker presets (--voice name=wav_path) + 4-slot speaker LRU + 8-slot style/voice caption LRU
    std::unordered_map<std::string, std::string> voice_presets;
    std::list<SpeakerCacheEntry> spk_lru;
    std::list<CaptionCacheEntry> style_lru;
    std::list<CaptionCacheEntry> voice_cap_lru;
    static constexpr size_t MAX_SPK_LRU = 4;
    static constexpr size_t MAX_CAP_LRU = 8;
    // Post-tokenization sequence & context caps (prevent quadratic attention OOM/DoS)
    static constexpr int MAX_TEXT_TOKENS         = 1024;
    static constexpr int MAX_CAPTION_TOKENS      = 512;
    static constexpr int MAX_SPEAKER_TOKENS      = 512;
    static constexpr int MAX_COMBINED_CTX_TOKENS = 2048;

    std::string default_ref_key;
    bool default_ref_is_latent = false;
    float max_ref_sec = 30.0f;
    MeanFlowDitCpu::ContextKV cached_ctx;
    std::mutex synth_mtx;

    void init(const std::string& model_path, const std::string& codec_path,
              int n_threads, const std::string& isa_override = "auto") {
        double t0 = now_ms();
        ops.init(n_threads, isa_override);
        model_store.load(model_path);
        codec_store.load(codec_path);
        tokenizer.load_from_blob(model_store.tok_blob.data(), model_store.tok_blob.size());

        text_mb.bind(model_store, "pretrained_text_backbone");
        cap_mb.bind(model_store,  "pretrained_caption_backbone");
        text_proj.bind(model_store,  "text_encoder",  "text_norm");
        style_proj.bind(model_store, "style_encoder", "style_norm");
        if (model_store.find("caption_encoder.projector.weight") && model_store.find("caption_norm.weight")) {
            voice_proj.bind(model_store, "caption_encoder", "caption_norm");
            has_voice_proj = true;
        }
        spk_enc.bind(model_store, "speaker_encoder", "speaker_norm");
        dur_pred.bind(model_store);
        dit.bind(model_store);
        has_fast24k   = codec_store.has_fast24k();
        has_dacvae48k = codec_store.has_dacvae48k();
        if (has_fast24k)   lfm_dec.bind(codec_store);
        if (has_dacvae48k) dac_dec48.bind(codec_store);
        if (!has_fast24k && !has_dacvae48k) {
            throw std::runtime_error("Loaded .ilfm codec contains neither fast24k nor dacvae48k decoder!");
        }
        default_decoder = has_fast24k ? DecoderChoice::Fast24k : DecoderChoice::Dacvae48k;
        dac_enc.bind(codec_store);

        const char* qname = (model_store.quant_mode == 0) ? "BF16"
                          : (model_store.quant_mode == 1) ? "INT8_DIT+BF16_ENC"
                          : "INT8_ALL";
        const auto& tp = ops.caps.topo;
        std::string decs;
        if (has_fast24k)   decs += "fast24k";
        if (has_dacvae48k) { if (!decs.empty()) decs += "+"; decs += "dacvae48k"; }
        std::printf("[INIT] Loaded in %.1f ms | ISA=%s | mode=%s | decoders=%s | threads=%d (phys=%d%s, logical=%d) | RSS=%.1f MiB | GPU VRAM=0 MiB\n",
                    now_ms() - t0, ops.K->name, qname, decs.c_str(), ops.pool.size(), tp.physical_cores,
                    tp.is_hybrid ? (", P=" + std::to_string(tp.p_cores)).c_str() : "",
                    tp.logical_cores, get_rss_mib());
        if (!ops.caps.brand.empty()) {
            std::printf("[CPU ] %s (best=%s, AVX2=%d, AVX_VNNI=%d, AVX512_VNNI=%d, AVX512_BF16=%d)\n",
                        ops.caps.brand.c_str(), isa_tier_name(ops.caps.best_tier),
                        ops.caps.supports(IsaTier::Avx2) ? 1 : 0,
                        ops.caps.supports(IsaTier::Avx2Vnni) ? 1 : 0,
                        ops.caps.supports(IsaTier::Avx512Vnni) ? 1 : 0,
                        ops.caps.supports(IsaTier::Avx512Full) ? 1 : 0);
        }
    }

    const SpeakerCacheEntry* get_or_load_speaker_locked(const std::string& key_or_path, bool is_latent = false) {
        if (key_or_path.empty()) return nullptr;
        std::string resolved = key_or_path;
        auto pit = voice_presets.find(key_or_path);
        if (pit != voice_presets.end()) resolved = pit->second;

        for (auto it = spk_lru.begin(); it != spk_lru.end(); ++it) {
            if (it->key == resolved) {
                spk_lru.splice(spk_lru.begin(), spk_lru, it);
                return &(*spk_lru.begin());
            }
        }

        SpeakerCacheEntry entry;
        entry.key = resolved;
        double t0 = now_ms();
        if (is_latent || (resolved.size() >= 4 && resolved.compare(resolved.size() - 4, 4, ".f32") == 0)) {
            auto ref_lat = read_bin<float>(resolved);
            if (ref_lat.empty() || (ref_lat.size() % 32) != 0) {
                throw std::invalid_argument("invalid_reference_latent");
            }
            int T_lat = (int)(ref_lat.size() / 32);
            int spk_toks = (T_lat + 3) / 4 + 1;
            if (spk_toks > MAX_SPEAKER_TOKENS) {
                throw std::invalid_argument("reference_too_long");
            }
            entry.len = spk_enc.forward(ops, ref_lat.data(), T_lat, true, entry.state);
            std::printf("[REF] Latent %s (%d frames) -> spk=%d tokens (%.1f ms)\n",
                        resolved.c_str(), T_lat, entry.len, now_ms() - t0);
        } else {
            int sr = 0;
            auto wav = load_wav_mono(resolved, sr, max_ref_sec);
            if (sr != 48000) wav = resample_sinc(wav, sr, 48000);
            normalize_lufs_bs1770(wav, 48000, -16.0f);
            int T_lat = 0;
            auto ref_lat = dac_enc.encode_48k(ops, wav, T_lat);
            if (((T_lat + 3) / 4 + 1) > MAX_SPEAKER_TOKENS) {
                throw std::invalid_argument("reference_too_long");
            }
            double t1 = now_ms();
            entry.len = spk_enc.forward(ops, ref_lat.data(), T_lat, true, entry.state);
            double t2 = now_ms();
            std::printf("[REF] WAV %s (%d Hz -> 48k, lat=%d frames, %.1f ms) -> spk=%d tokens (%.1f ms)\n",
                        resolved.c_str(), sr, T_lat, t1 - t0, entry.len, t2 - t1);
        }
        spk_lru.push_front(std::move(entry));
        if (spk_lru.size() > MAX_SPK_LRU) spk_lru.pop_back();
        return &(*spk_lru.begin());
    }

    void set_reference_wav(const std::string& wav_path) {
        std::lock_guard<std::mutex> lk(synth_mtx);
        (void)get_or_load_speaker_locked(wav_path, false);
        default_ref_key = wav_path;
        default_ref_is_latent = false;
    }

    void set_reference_latent(const std::string& lat_path) {
        std::lock_guard<std::mutex> lk(synth_mtx);
        (void)get_or_load_speaker_locked(lat_path, true);
        default_ref_key = lat_path;
        default_ref_is_latent = true;
    }

    const CaptionCacheEntry* encode_caption_cached_locked(
            const std::string& cap, const ConditionProjectorCpu& proj, std::list<CaptionCacheEntry>& lru) {
        if (cap.empty()) return nullptr;
        for (auto it = lru.begin(); it != lru.end(); ++it) {
            if (it->key == cap) {
                lru.splice(lru.begin(), lru, it);
                return &(*lru.begin());
            }
        }
        CaptionCacheEntry e;
        e.key = cap;
        auto ids = tokenizer.encode(cap, true);
        if ((int)ids.size() > MAX_CAPTION_TOKENS) {
            throw std::invalid_argument("caption_too_long");
        }
        e.len = (int)ids.size();
        std::vector<float> mb;
        cap_mb.forward(ops, ids, mb);
        proj.forward(ops, mb.data(), e.len, e.state);
        e.mean.assign(512, 0.0f);
        for (int i = 0; i < e.len; ++i)
            for (int d = 0; d < 512; ++d) e.mean[d] += e.state[(size_t)i * 512 + d];
        for (int d = 0; d < 512; ++d) e.mean[d] /= (float)std::max(1, e.len);

        lru.push_front(std::move(e));
        if (lru.size() > MAX_CAP_LRU) lru.pop_back();
        return &(*lru.begin());
    }

    DecoderChoice resolve_decoder(const std::string& name) const {
        std::string low = name;
        for (char& ch : low) if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
        if (low.empty() || low == "auto") return default_decoder;
        if (low == "fast24k" || low == "fast" || low == "lfm" || low == "lfm24k" || low == "24k") {
            if (!has_fast24k) throw std::invalid_argument("Requested decoder 'fast24k' is not present in loaded .ilfm codec");
            return DecoderChoice::Fast24k;
        }
        if (low == "dacvae48k" || low == "dacvae" || low == "orig48k" || low == "48k") {
            if (!has_dacvae48k) throw std::invalid_argument("Requested decoder 'dacvae48k' is not present in loaded .ilfm codec (use Irodori_DualCodec_F32.ilfm)");
            return DecoderChoice::Dacvae48k;
        }
        throw std::invalid_argument("Unknown decoder: '" + name + "' (expected auto|fast24k|dacvae48k)");
    }

    SynthResult synthesize(const std::string& raw_text, const std::string& style_cap = "",
                           int steps = 4, uint64_t seed = 42, float dur_scale = 1.0f,
                           int forced_frames = 0, const float* external_noise = nullptr,
                           bool apply_trim = true, bool apply_limiter = true,
                           const std::string& voice_key = "", const std::string& voice_cap = "",
                           int output_sr = 0, const std::string& decoder_req = "",
                           bool strict_voice_whitelist = false) {
        std::lock_guard<std::mutex> lk(synth_mtx);
        if (steps < 1 || steps > 64) {
            throw std::invalid_argument("invalid_steps");
        }
        SynthResult res;
        DecoderChoice dec_sel = resolve_decoder(decoder_req);
        int native_sr = (dec_sel == DecoderChoice::Dacvae48k) ? 48000 : 24000;
        res.used_decoder = dec_sel;
        res.sample_rate  = (output_sr == 24000 || output_sr == 48000) ? output_sr : native_sr;
        double t_start = now_ms();

        // 0. Resolve speaker (default/none or voice preset; HTTP enforces strict whitelist!)
        std::string vlow = voice_key;
        for (char& ch : vlow) if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
        const SpeakerCacheEntry* spk_e = nullptr;
        if (voice_key.empty() || vlow == "default") {
            if (!default_ref_key.empty()) {
                spk_e = get_or_load_speaker_locked(default_ref_key, default_ref_is_latent);
            }
        } else if (vlow == "none") {
            spk_e = nullptr;
        } else if (strict_voice_whitelist) {
            auto pit = voice_presets.find(voice_key);
            if (pit == voice_presets.end()) {
                throw std::invalid_argument("unknown_voice");
            }
            spk_e = get_or_load_speaker_locked(pit->second, false);
        } else {
            spk_e = get_or_load_speaker_locked(voice_key, false);
        }

        // 1. Normalize & Tokenize (enforce post-tokenization sequence limits!)
        double t0 = now_ms();
        std::string norm_text = ird_tok::normalize_text(raw_text, true);
        auto text_ids = tokenizer.encode(norm_text, true);
        int St = (int)text_ids.size();
        if (St <= 0 || St > MAX_TEXT_TOKENS) {
            throw std::invalid_argument("text_too_long");
        }
        res.tok_ms = now_ms() - t0;

        // 2. Encode text (+ cached style & voice captions!)
        t0 = now_ms();
        std::vector<float> mb_h, text_st;
        text_mb.forward(ops, text_ids, mb_h);
        text_proj.forward(ops, mb_h.data(), St, text_st);

        const CaptionCacheEntry* style_e = encode_caption_cached_locked(style_cap, style_proj, style_lru);
        const CaptionCacheEntry* voice_e = has_voice_proj
            ? encode_caption_cached_locked(voice_cap, voice_proj, voice_cap_lru)
            : nullptr;
        const int Ss_tok  = spk_e   ? spk_e->len   : 0;
        const int Sst_tok = style_e ? style_e->len : 0;
        const int Svc_tok = voice_e ? voice_e->len : 0;
        if (St + Ss_tok + Svc_tok + Sst_tok > MAX_COMBINED_CTX_TOKENS) {
            throw std::invalid_argument("context_too_long");
        }
        res.enc_ms = now_ms() - t0;

        // 3. Duration Predictor
        t0 = now_ms();
        if (forced_frames > 0) {
            res.target_frames = std::max(25, std::min(1500, forced_frames));
        } else {
            const float* spk0 = (spk_e && spk_e->len > 0) ? spk_e->state.data() : nullptr;
            float pred_f = dur_pred.predict_frames(
                ops, text_ids, text_st.data(), spk0,
                voice_e ? voice_e->mean.data() : nullptr,
                style_e ? style_e->mean.data() : nullptr);
            int tf = (int)std::lrintf(pred_f * dur_scale);
            res.target_frames = std::max(25, std::min(1500, tf));
        }
        res.dur_ms = now_ms() - t0;

        // 4. Project ContextKV (reusing persistent cached_ctx!)
        t0 = now_ms();
        dit.project_context(
            ops,
            text_st.data(), St,
            (spk_e && spk_e->len > 0) ? spk_e->state.data() : nullptr, spk_e ? spk_e->len : 0,
            style_e ? style_e->state.data() : nullptr, style_e ? style_e->len : 0,
            cached_ctx,
            voice_e ? voice_e->state.data() : nullptr, voice_e ? voice_e->len : 0);
        res.ctx_ms = now_ms() - t0;

        // 5. MeanFlow DiT
        t0 = now_ms();
        std::vector<float> noise_buf;
        const float* noise_ptr = external_noise;
        if (!noise_ptr) {
            noise_buf = MeanFlowDitCpu::draw_initial_noise(seed, res.target_frames);
            noise_ptr = noise_buf.data();
        }
        std::vector<float> lat_out;
        dit.sample_euler(ops, noise_ptr, res.target_frames, steps, cached_ctx, lat_out);
        res.dit_ms = now_ms() - t0;

        // 6. Tail trim (pre-truncate to kept + rf_pad!) + selected 100% FP32 Decoder + optional SR conversion
        t0 = now_ms();
        int kept = res.target_frames;
        if (apply_trim) {
            int flat = MeanFlowDitCpu::find_flattening_point(lat_out.data(), res.target_frames);
            if (flat > 0 && flat < kept) kept = flat;
        }
        res.kept_frames = kept;
        const int rf_pad = (dec_sel == DecoderChoice::Dacvae48k)
            ? DacvaeDecoder48kCpu::RF_PAD
            : LfmFastDecoderCpu::RF_PAD; // 10 for dacvae48k, 36 for fast24k!
        const int dec_frames = std::min(res.target_frames, kept + rf_pad);
        std::vector<float> wav_native;
        if (dec_sel == DecoderChoice::Dacvae48k) {
            dac_dec48.decode(ops, lat_out.data(), dec_frames, wav_native);
            if (kept < dec_frames) {
                wav_native.resize((size_t)kept * DacvaeDecoder48kCpu::HOP_LENGTH);
            }
        } else {
            lfm_dec.decode(ops, lat_out.data(), dec_frames, wav_native);
            if (kept < dec_frames) {
                wav_native.resize((size_t)kept * LfmFastDecoderCpu::SPF);
            }
        }
        const bool resampled = (res.sample_rate != native_sr);
        if (resampled) {
            res.wav_out = resample_sinc(wav_native, native_sr, res.sample_rate);
        } else {
            res.wav_out.swap(wav_native);
        }
        float pk = 0.0f;
        for (float v : res.wav_out) pk = std::max(pk, std::abs(v));
        res.raw_peak = pk;
        if (apply_limiter && (dec_sel == DecoderChoice::Fast24k || resampled || res.raw_peak > 0.999f)) {
            soft_clip_limiter(res.wav_out, 0.95f);
        }
        res.dec_ms = now_ms() - t0;
        res.total_ms = now_ms() - t_start;
        return res;
    }

    int verify_gold(const std::string& gold_dir, const std::string& ref_wav, const std::string& out_wav) {
        std::printf("\n================ GOLD PARITY VERIFICATION [ISA=%s] ================\n", ops.K->name);

        auto g_ids    = read_bin<int32_t>(gold_dir + "/case01_text_ids.i32");
        auto g_mb     = read_bin<float>(gold_dir + "/case01_mb_hidden.f32");
        auto g_txt    = read_bin<float>(gold_dir + "/case01_text_state.f32");
        auto g_reflat = read_bin<float>(gold_dir + "/ref_latent.f32");
        auto g_spk    = read_bin<float>(gold_dir + "/case01_speaker_state.f32");
        auto g_noise  = read_bin<float>(gold_dir + "/case01_init_noise.f32");
        auto g_v0     = read_bin<float>(gold_dir + "/case01_dit_v0.f32");
        auto g_lat    = read_bin<float>(gold_dir + "/case01_dit_latent.f32");

        int St = (int)g_ids.size();
        if (St <= 0 || g_reflat.empty() || (g_reflat.size() % 32) != 0 ||
            g_spk.empty() || (g_spk.size() % 768) != 0 ||
            g_noise.empty() || (g_noise.size() % 32) != 0 ||
            g_mb.size() != (size_t)St * 768 || g_txt.size() != (size_t)St * 512 ||
            g_v0.size() != g_noise.size() || g_lat.size() != g_noise.size()) {
            std::fprintf(stderr, "[GOLD ERROR] Invalid or mismatched gold tensor sizes in %s\n", gold_dir.c_str());
            return 1;
        }
        int T_ref = (int)(g_reflat.size() / 32);
        int Ss = (int)(g_spk.size() / 768);
        int S_lat = (int)(g_noise.size() / 32);

        std::string case01_text = u8"おはよう、指揮官。今日もいい天気ですね。温かい紅茶を淹れておきましたから、少し休憩しましょうか。";
        auto got_ids = tokenizer.encode(ird_tok::normalize_text(case01_text, true), true);
        bool tok_ok = (got_ids == g_ids);
        std::printf("[0. Tokenizer]    len=%zu vs gold=%zu -> %s\n", got_ids.size(), g_ids.size(), tok_ok ? "EXACT MATCH" : "MISMATCH!");

        bool enc_ok = true;
        if (!ref_wav.empty()) {
            if (!dac_enc.bound) {
                std::fprintf(stderr, "[GOLD ERROR] --ref-wav provided, but loaded .ilfm codec has no DACVAE encoder\n");
                enc_ok = false;
            } else {
                double t0 = now_ms();
                int sr = 0;
                auto w = load_wav_mono(ref_wav, sr, max_ref_sec);
                if (sr != 48000) w = resample_sinc(w, sr, 48000);
                normalize_lufs_bs1770(w, 48000, -16.0f);
                int got_T = 0;
                auto got_lat = dac_enc.encode_48k(ops, w, got_T);
                double dt = now_ms() - t0;
                auto pm = calc_parity(got_lat, g_reflat);
                if (got_T == T_ref && pm.valid) {
                    std::printf("[1. DACVAE Enc]   T=%d | SNR=%6.2f dB | max=%.5f | cos=%.6f | %.1f ms\n",
                                got_T, pm.snr_db, pm.max_abs, pm.cos_sim, dt);
                } else {
                    std::printf("[1. DACVAE Enc]   FAILED (T=%d vs gold=%d, valid=%d) | %.1f ms\n",
                                got_T, T_ref, pm.valid ? 1 : 0, dt);
                    enc_ok = false;
                }
            }
        }

        double t0 = now_ms();
        std::vector<float> got_mb;
        text_mb.forward(ops, g_ids, got_mb);
        double t_mb = now_ms() - t0;
        auto pm_mb = calc_parity(got_mb, g_mb);
        std::printf("[2. ModernBERT]   valid=%d | SNR=%6.2f dB | max=%.5f | cos=%.6f | %.1f ms\n",
                    pm_mb.valid ? 1 : 0, pm_mb.snr_db, pm_mb.max_abs, pm_mb.cos_sim, t_mb);

        t0 = now_ms();
        std::vector<float> got_txt;
        text_proj.forward(ops, got_mb.data(), St, got_txt);
        double t_tp = now_ms() - t0;
        auto pm_txt = calc_parity(got_txt, g_txt);
        std::printf("[3. TextProj]     valid=%d | SNR=%6.2f dB | max=%.5f | cos=%.6f | %.1f ms\n",
                    pm_txt.valid ? 1 : 0, pm_txt.snr_db, pm_txt.max_abs, pm_txt.cos_sim, t_tp);

        t0 = now_ms();
        std::vector<float> got_spk;
        int got_ss = spk_enc.forward(ops, g_reflat.data(), T_ref, true, got_spk);
        double t_spk = now_ms() - t0;
        auto pm_spk = calc_parity(got_spk, g_spk);
        std::printf("[4. SpeakerEnc]   Ss=%d (gold=%d) | valid=%d | SNR=%6.2f dB | max=%.5f | cos=%.6f | %.1f ms\n",
                    got_ss, Ss, pm_spk.valid ? 1 : 0, pm_spk.snr_db, pm_spk.max_abs, pm_spk.cos_sim, t_spk);

        t0 = now_ms();
        float pred_f = dur_pred.predict_frames(ops, g_ids, got_txt.data(), got_spk.data(), nullptr, nullptr);
        double t_dur = now_ms() - t0;
        bool dur_ok = std::isfinite(pred_f) && pred_f > 0.0f;
        std::printf("[5. DurationPred] pred=%.2f frames (round=%d vs gold=%d) | %.1f ms\n",
                    pred_f, dur_ok ? (int)std::lrintf(pred_f) : -1, S_lat, t_dur);

        t0 = now_ms();
        MeanFlowDitCpu::ContextKV ctx;
        dit.project_context(ops, got_txt.data(), St, got_spk.data(), got_ss, nullptr, 0, ctx);
        double t_ctx = now_ms() - t0;

        t0 = now_ms();
        std::vector<float> got_lat, got_v0;
        dit.sample_euler(ops, g_noise.data(), S_lat, 4, ctx, got_lat, &got_v0);
        double t_dit = now_ms() - t0;

        auto pm_v0  = calc_parity(got_v0,  g_v0);
        auto pm_lat = calc_parity(got_lat, g_lat);
        std::printf("[6a. DiT Step0 v] valid=%d | SNR=%6.2f dB | max=%.5f | cos=%.6f\n",
                    pm_v0.valid ? 1 : 0, pm_v0.snr_db, pm_v0.max_abs, pm_v0.cos_sim);
        std::printf("[6b. DiT 4-Step]  valid=%d | SNR=%6.2f dB | max=%.5f | cos=%.6f | ctx=%.1f ms + dit4=%.1f ms\n",
                    pm_lat.valid ? 1 : 0, pm_lat.snr_db, pm_lat.max_abs, pm_lat.cos_sim, t_ctx, t_dit);

        bool lfm_ok = true;
        bool lfm_ran = false;
        double t_dec_e2e = 0.0;
        std::vector<float> e2e_wav_out;
        int e2e_sr = 24000;

        if (has_fast24k) {
            std::string g24_path = gold_dir + "/case01_lfm_wav_raw.f32";
            if (!std::filesystem::exists(utf8_to_fs_path(g24_path))) {
                std::fprintf(stderr, "[GOLD ERROR] Missing required LFM gold file: %s\n", g24_path.c_str());
                lfm_ok = false;
            } else {
                auto g_wav = read_bin<float>(g24_path);
                if (g_wav.empty()) {
                    std::fprintf(stderr, "[GOLD ERROR] Empty LFM gold file: %s\n", g24_path.c_str());
                    lfm_ok = false;
                } else {
                    t0 = now_ms();
                    std::vector<float> got_wav_gold;
                    lfm_dec.decode(ops, g_lat.data(), S_lat, got_wav_gold);
                    double t_dec_gold = now_ms() - t0;
                    auto pm_dec = calc_parity(got_wav_gold, g_wav);
                    std::printf("[7a. LFM Dec(G)]  valid=%d | SNR=%6.2f dB | max=%.6f | cos=%.7f | %.1f ms (%.2fs audio!)\n",
                                pm_dec.valid ? 1 : 0, pm_dec.snr_db, pm_dec.max_abs, pm_dec.cos_sim, t_dec_gold, (double)got_wav_gold.size() / 24000.0);

                    t0 = now_ms();
                    std::vector<float> got_wav_e2e;
                    lfm_dec.decode(ops, got_lat.data(), S_lat, got_wav_e2e);
                    t_dec_e2e = now_ms() - t0;
                    auto pm_e2e = calc_parity(got_wav_e2e, g_wav);
                    std::printf("[7b. E2E Audio]   valid=%d | SNR=%6.2f dB | max=%.5f | cos=%.6f | dec=%.1f ms\n",
                                pm_e2e.valid ? 1 : 0, pm_e2e.snr_db, pm_e2e.max_abs, pm_e2e.cos_sim, t_dec_e2e);

                    lfm_ran = true;
                    lfm_ok = (pm_dec.valid && pm_e2e.valid && pm_dec.snr_db > 70.0);
                    e2e_wav_out = std::move(got_wav_e2e);
                    e2e_sr = 24000;
                }
            }
        } else {
            std::printf("[7a. LFM Dec(G)]  SKIPPED (loaded .ilfm codec has no fast24k decoder)\n");
        }

        bool dac48_ok = true;
        bool dac48_ran = false;
        if (has_dacvae48k) {
            std::string g48_path = gold_dir + "/case01_dacvae48k_wav_raw.f32";
            if (std::filesystem::exists(utf8_to_fs_path(g48_path))) {
                auto g_wav48 = read_bin<float>(g48_path);
                t0 = now_ms();
                std::vector<float> got_wav48;
                dac_dec48.decode(ops, g_lat.data(), S_lat, got_wav48);
                double t_dec48 = now_ms() - t0;
                auto pm_d48 = calc_parity(got_wav48, g_wav48);
                std::printf("[7c. DACVAE48(G)] valid=%d | SNR=%6.2f dB | max=%.6f | cos=%.7f | %.1f ms (%.2fs@48k!)\n",
                            pm_d48.valid ? 1 : 0, pm_d48.snr_db, pm_d48.max_abs, pm_d48.cos_sim, t_dec48, (double)got_wav48.size() / 48000.0);
                dac48_ran = true;
                dac48_ok = (pm_d48.valid && pm_d48.snr_db > 90.0);
                if (!has_fast24k) {
                    t0 = now_ms();
                    std::vector<float> got_wav48_e2e;
                    dac_dec48.decode(ops, got_lat.data(), S_lat, got_wav48_e2e);
                    t_dec_e2e = now_ms() - t0;
                    auto pm_d48_e2e = calc_parity(got_wav48_e2e, g_wav48);
                    std::printf("[7d. E2E Audio48] valid=%d | SNR=%6.2f dB | max=%.5f | cos=%.6f | dec=%.1f ms\n",
                                pm_d48_e2e.valid ? 1 : 0, pm_d48_e2e.snr_db, pm_d48_e2e.max_abs, pm_d48_e2e.cos_sim, t_dec_e2e);
                    dac48_ok = (dac48_ok && pm_d48_e2e.valid);
                    e2e_wav_out = std::move(got_wav48_e2e);
                    e2e_sr = 48000;
                }
            } else if (!has_fast24k) {
                std::fprintf(stderr, "[GOLD ERROR] Missing required DACVAE 48k gold file for dacvae48k-only codec: %s\n", g48_path.c_str());
                dac48_ok = false;
            }
        }
        bool any_dec_verified = (lfm_ran || dac48_ran);
        if (!any_dec_verified) {
            std::fprintf(stderr, "[GOLD ERROR] No decoder gold verification ran for loaded .ilfm codec\n");
        }

        double steady_total = t_mb + t_tp + t_dur + t_ctx + t_dit + t_dec_e2e;
        double audio_sec = (double)e2e_wav_out.size() / (double)e2e_sr;
        std::printf("[SUMMARY] ISA=%s Cached-Spk E2E (%.2fs@%dHz): enc=%.1f + dur=%.1f + ctx=%.1f + dit4=%.1f + dec=%.1f = %.1f ms (RTF=%.4f, %.1fx RT) | RSS=%.1f MiB\n",
                    ops.K->name, audio_sec, e2e_sr, t_mb + t_tp, t_dur, t_ctx, t_dit, t_dec_e2e,
                    steady_total, (steady_total / 1000.0) / std::max(audio_sec, 1e-9),
                    audio_sec / std::max(steady_total / 1000.0, 1e-9), get_rss_mib());

        if (!out_wav.empty() && !e2e_wav_out.empty()) {
            soft_clip_limiter(e2e_wav_out, 0.95f);
            write_wav_pcm16(out_wav, e2e_wav_out.data(), e2e_wav_out.size(), e2e_sr);
            std::printf("[SAVED] %s\n", out_wav.c_str());
        }
        double min_lat_snr = (model_store.quant_mode == 0) ? 18.0 : 15.0;
        double min_v0_snr  = (model_store.quant_mode == 0) ? 24.0 : 20.0;
        return (tok_ok && enc_ok && dur_ok && any_dec_verified &&
                pm_mb.valid && pm_txt.valid && pm_spk.valid &&
                lfm_ok && dac48_ok &&
                pm_v0.valid && pm_lat.valid &&
                pm_v0.snr_db > min_v0_snr && pm_lat.snr_db > min_lat_snr) ? 0 : 1;
    }
};

int main(int argc, char** argv) {
    try {
        std::vector<std::string> args_utf8;
#ifdef _WIN32
        SetConsoleOutputCP(CP_UTF8);
        int wargc = 0;
        LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
        if (wargv && wargc > 0) {
            args_utf8.reserve((size_t)wargc);
            for (int i = 0; i < wargc; ++i) {
                args_utf8.push_back(wide_to_utf8(wargv[i]));
            }
            LocalFree(wargv);
        } else
#endif
        {
            for (int i = 0; i < argc; ++i) args_utf8.emplace_back(argv[i]);
        }

        std::string model_path, codec_path, ref_wav, ref_lat, text, text_file, style, voice_cap, out_wav, gold_dir;
        std::string isa_override = "auto", decoder_choice = "auto";
        std::string host = "127.0.0.1";
        std::vector<std::pair<std::string, std::string>> voice_args;
        int port = 8099, threads = 0, steps = 4, forced_frames = 0, output_sr = 0;
        uint64_t seed = 42;
        float dur_scale = 1.0f, max_ref_sec = 30.0f;
        bool api_mode = false, bench_mode = false, show_info = false;

        for (size_t i = 1; i < args_utf8.size(); ++i) {
            const std::string& a = args_utf8[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= args_utf8.size()) throw std::runtime_error("Missing value for " + a);
                return args_utf8[++i];
            };
            if      (a == "--model")           model_path    = next();
            else if (a == "--codec")           codec_path    = next();
            else if (a == "--ref-wav")         ref_wav       = next();
            else if (a == "--ref-lat")         ref_lat       = next();
            else if (a == "--text")            text          = next();
            else if (a == "--text-file")       text_file     = next();
            else if (a == "--style" || a == "--instructions") style = next();
            else if (a == "--voice-caption")   voice_cap     = next();
            else if (a == "--voice") {
                std::string kv = next();
                size_t eq = kv.find('=');
                if (eq == std::string::npos || eq == 0 || eq + 1 >= kv.size())
                    throw std::runtime_error("--voice requires name=wav_path");
                voice_args.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
            }
            else if (a == "--out" || a == "--output") out_wav = next();
            else if (a == "--verify-gold")     gold_dir      = next();
            else if (a == "--threads")         threads       = std::stoi(next());
            else if (a == "--isa")             isa_override  = next();
            else if (a == "--decoder")         decoder_choice = next();
            else if (a == "--steps" || a == "--num-steps") steps = std::stoi(next());
            else if (a == "--seed")            seed          = std::stoull(next());
            else if (a == "--frames")          forced_frames = std::stoi(next());
            else if (a == "--duration-scale")  dur_scale     = std::stof(next());
            else if (a == "--output-sr")       output_sr     = std::stoi(next());
            else if (a == "--max-ref-sec")     max_ref_sec   = std::stof(next());
            else if (a == "--host")            host          = next();
            else if (a == "--port")            port          = std::stoi(next());
            else if (a == "--api")             api_mode      = true;
            else if (a == "--bench")           bench_mode    = true;
            else if (a == "--cpu-info")        show_info     = true;
            else if (a == "--help" || a == "-h") {
                std::printf(
                    "irodori_cpu.exe v2.3 — Universal Multi-ISA Pure-CPU Irodori-TTS v5-Small-MF DualCodec\n"
                    "Usage:\n"
                    "  irodori_cpu --model <.icpu> --codec <.ilfm> [options]\n"
                    "Options:\n"
                    "  --ref-wav <wav>          Reference speaker WAV (8/16/24/32 PCM or 32f/64f, any SR)\n"
                    "  --ref-lat <f32>          Pre-encoded 32-dim reference latent\n"
                    "  --voice <name=wav>       Register named voice preset for HTTP API (repeatable)\n"
                    "  --text <str>             UTF-8 text to synthesize\n"
                    "  --text-file <path>       UTF-8 text file (auto-strips BOM)\n"
                    "  --style / --instructions Style caption\n"
                    "  --voice-caption <str>    Voice description caption (works even without ref WAV)\n"
                    "  --out <wav>              Output WAV path (UTF-8 safe)\n"
                    "  --decoder <mode>         auto|fast24k|dacvae48k (default: fast24k; dual-codec .ilfm supports both!)\n"
                    "  --output-sr <0|24000|48000> Output sample rate (0 = native rate of active decoder)\n"
                    "  --threads <N>            Worker threads (0 = auto physical/P-cores)\n"
                    "  --isa <tier>             auto|avx512|avx512_vnni|avx2_vnni|avx2|scalar\n"
                    "  --steps <N>              MeanFlow Euler steps (default: 4; 3-4 verified)\n"
                    "  --seed <N>               RNG seed (default: 42)\n"
                    "  --duration-scale <F>     Duration multiplier (default: 1.0)\n"
                    "  --max-ref-sec <F>        Max reference WAV duration in seconds (default: 30.0)\n"
                    "  --verify-gold <dir>      Run gold parity suite\n"
                    "  --bench                  Run 4-case warm benchmark\n"
                    "  --api [--host 127.0.0.1 --port 8099] Start non-blocking OpenAI-compatible HTTP server\n"
                    "  --cpu-info               Print detected CPU topology & supported ISA tiers\n");
                return 0;
            }
        }

        if (show_info) {
            auto caps = detect_cpu_caps();
            std::printf("CPU       : %s\n", caps.brand.c_str());
            std::printf("Topology  : physical=%d, p_cores=%d, logical=%d, hybrid=%s\n",
                        caps.topo.physical_cores, caps.topo.p_cores, caps.topo.logical_cores,
                        caps.topo.is_hybrid ? "yes" : "no");
            std::printf("Best ISA  : %s\n", isa_tier_name(caps.best_tier));
            std::printf("Supported : SCALAR=%d AVX2_FMA=%d AVX2_VNNI=%d AVX512_VNNI=%d AVX512_FULL=%d\n",
                        caps.supports(IsaTier::Scalar) ? 1 : 0,
                        caps.supports(IsaTier::Avx2) ? 1 : 0,
                        caps.supports(IsaTier::Avx2Vnni) ? 1 : 0,
                        caps.supports(IsaTier::Avx512Vnni) ? 1 : 0,
                        caps.supports(IsaTier::Avx512Full) ? 1 : 0);
            return 0;
        }

        if (model_path.empty() || codec_path.empty()) {
            std::fprintf(stderr, "Usage: irodori_cpu --model <.icpu> --codec <.ilfm> [--ref-wav <wav>] [--text <str> --out <wav>] [--verify-gold <dir>] [--bench] [--api] [--isa auto] [--threads 0]\n");
            return 2;
        }
        if (output_sr != 0 && output_sr != 24000 && output_sr != 48000) {
            throw std::runtime_error("--output-sr must be 0 (native), 24000, or 48000");
        }

        IrodoriCpuEngine eng;
        eng.max_ref_sec = max_ref_sec;
        eng.init(model_path, codec_path, threads, isa_override);
        eng.default_decoder = eng.resolve_decoder(decoder_choice);
        int eff_default_sr = (output_sr > 0) ? output_sr
                           : ((eng.default_decoder == DecoderChoice::Dacvae48k) ? 48000 : 24000);
        for (const auto& kv : voice_args) eng.voice_presets[kv.first] = kv.second;

        if (!gold_dir.empty()) {
            return eng.verify_gold(gold_dir, ref_wav, out_wav);
        }

        if (!ref_lat.empty()) eng.set_reference_latent(ref_lat);
        else if (!ref_wav.empty()) eng.set_reference_wav(ref_wav);

        if (bench_mode) {
            struct Case { const char* tag; const char* txt; };
            Case cases[] = {
                {"01_daily",   u8"おはよう、指揮官。今日もいい天気ですね。温かい紅茶を淹れておきましたから、少し休憩しましょうか。"},
                {"02_gentle",  u8"無理はしないでくださいね。疲れたときは、いつでも私に甘えていいんですよ。"},
                {"03_whisper", u8"<whisper>[soft breathy giggle]指揮官、そんなに近づいたら……心臓の音が聞こえちゃいますよ？</whisper>"},
                {"04_short",   u8"指揮官、おかえりなさい！"},
            };
            (void)eng.synthesize(cases[3].txt, style, steps, seed, dur_scale, 0, nullptr, true, true, "", voice_cap, output_sr, decoder_choice);

            std::printf("\n================ BENCHMARK [ISA=%s, dec=%s, threads=%d, steps=%d, sr=%d, RSS=%.1f MiB] ================\n",
                        eng.ops.K->name, decoder_name(eng.default_decoder), eng.ops.pool.size(), steps, eff_default_sr, get_rss_mib());
            for (const auto& c : cases) {
                auto r = eng.synthesize(c.txt, style, steps, seed, dur_scale, 0, nullptr, true, true, "", voice_cap, output_sr, decoder_choice);
                double sec = (double)r.wav_out.size() / (double)r.sample_rate;
                double rtf = (r.total_ms / 1000.0) / std::max(sec, 1e-6);
                std::printf("  %-11s | %5.2fs (%3df) | enc=%5.1f dur=%4.1f ctx=%4.1f dit=%6.1f dec=%5.1f | TOT=%6.1f ms | RTF=%.4f (%5.1fx RT) | peak=%.3f\n",
                            c.tag, sec, r.kept_frames, r.enc_ms, r.dur_ms, r.ctx_ms, r.dit_ms, r.dec_ms,
                            r.total_ms, rtf, 1.0 / std::max(rtf, 1e-6), r.raw_peak);
                if (!out_wav.empty()) {
                    std::string p = out_wav + "_" + c.tag + ".wav";
                    write_wav_pcm16(p, r.wav_out.data(), r.wav_out.size(), r.sample_rate);
                }
            }
            std::printf("[RSS after bench] %.1f MiB (GPU VRAM = 0 MiB)\n", get_rss_mib());
            return 0;
        }

        if (api_mode) {
            double tw0 = now_ms();
            (void)eng.synthesize(u8"こんにちは。", "", steps, seed, 1.0f, 0, nullptr, true, true, "", "", output_sr, decoder_choice);
            std::printf("[WARMUP] API mmap warmup done in %.1f ms | ISA=%s | dec=%s | RSS=%.1f MiB | GPU VRAM=0 MiB\n",
                        now_ms() - tw0, eng.ops.K->name, decoder_name(eng.default_decoder), get_rss_mib());
            std::fflush(stdout);

            std::atomic<uint64_t> seed_counter{1000};
            const char* qname = (eng.model_store.quant_mode == 0) ? "bf16"
                              : (eng.model_store.quant_mode == 1) ? "int8_dit" : "int8_all";

            auto make_health = [&]() -> std::string {
                std::string avail = "[";
                if (eng.has_fast24k)   avail += "\"fast24k\"";
                if (eng.has_dacvae48k) { if (avail.size() > 1) avail += ","; avail += "\"dacvae48k\""; }
                avail += "]";
                char buf[640];
                std::snprintf(
                    buf, sizeof(buf),
                    "{\"status\":\"ok\",\"engine\":\"irodori-cpu\",\"version\":\"2.3\","
                    "\"isa\":\"%s\",\"quant_mode\":\"%s\",\"default_decoder\":\"%s\","
                    "\"available_decoders\":%s,\"sample_rate\":%d,"
                    "\"vram_mb\":0,\"threads\":%d,\"rss_mib\":%.1f",
                    eng.ops.K->name, qname, decoder_name(eng.default_decoder),
                    avail.c_str(), eff_default_sr, eng.ops.pool.size(), get_rss_mib());
                std::string s(buf);
                const char* inst = std::getenv("IRODORI_INSTANCE_ID");
                if (inst && inst[0] != '\0') {
                    bool ok = true;
                    for (const char* q = inst; *q; ++q)
                        if (!std::isalnum((unsigned char)*q) && *q != '-' && *q != '_') { ok = false; break; }
                    if (ok) s += ",\"instance_id\":\"" + std::string(inst) + "\"";
                }
                s += "}";
                return s;
            };

            return ird_http::run_server(host, port, make_health, [&](const ird_http::SpeechRequest& req) {
                ird_http::SpeechResponse resp;
                try {
                    int use_steps = (req.steps > 0) ? req.steps : steps;
                    uint64_t use_seed = req.has_seed ? req.seed : seed_counter.fetch_add(1);
                    float use_dscale = (req.duration_scale > 0.0f) ? req.duration_scale : (1.0f / req.speed);
                    int use_frames = (req.seconds > 0.0f) ? (int)std::lrintf(req.seconds * 25.0f) : 0;
                    int use_sr = (req.sample_rate > 0) ? req.sample_rate : output_sr;
                    const std::string& use_dec = !req.decoder.empty() ? req.decoder : decoder_choice;

                    auto r = eng.synthesize(
                        req.input, req.style, use_steps, use_seed, use_dscale,
                        use_frames, nullptr, req.trim_tail, true,
                        req.voice, req.voice_caption, use_sr, use_dec,
                        /*strict_voice_whitelist=*/true);

                    resp.extra_headers = "X-Audio-Sample-Rate: " + std::to_string(r.sample_rate) + "\r\n"
                                       + "X-Irodori-Decoder: " + std::string(decoder_name(r.used_decoder)) + "\r\n";
                    if (req.format == "pcm") {
                        resp.content_type = "audio/pcm";
                        resp.body = encode_pcm16_le(r.wav_out.data(), r.wav_out.size());
                    } else {
                        resp.content_type = "audio/wav";
                        resp.body = encode_wav_pcm16(r.wav_out.data(), r.wav_out.size(), r.sample_rate);
                    }
                    double sec = (double)r.wav_out.size() / (double)r.sample_rate;
                    std::printf("[API 200] dec=%s %.2fs@%dHz (%df, steps=%d) in %.1f ms (enc=%.1f dit=%.1f dec=%.1f, RTF=%.3f)\n",
                                decoder_name(r.used_decoder), sec, r.sample_rate, r.kept_frames, use_steps,
                                r.total_ms, r.enc_ms, r.dit_ms, r.dec_ms, (r.total_ms / 1000.0) / std::max(sec, 1e-6));
                    std::fflush(stdout);
                } catch (const std::invalid_argument& e) {
                    resp.status = 400;
                    std::string em = e.what();
                    if (em == "unknown_voice" || em == "text_too_long" || em == "caption_too_long" ||
                        em == "context_too_long" || em == "reference_too_long" || em == "invalid_steps") {
                        resp.error = em;
                    } else if (em.find("not present") != std::string::npos) {
                        resp.error = "decoder_unavailable";
                    } else {
                        resp.error = "invalid_request";
                    }
                    std::fprintf(stderr, "[API 400] %s\n", resp.error.c_str());
                    std::fflush(stderr);
                } catch (const std::exception&) {
                    resp.status = 500;
                    resp.error = "synthesis_failed";
                    std::fprintf(stderr, "[API 500] synthesis_failed\n");
                    std::fflush(stderr);
                }
                return resp;
            });
        }

        if (!text_file.empty()) {
            text = read_text_utf8_nobom(text_file);
        }
        if (text.empty()) throw std::runtime_error("Provide --text, --text-file, --verify-gold, --bench, or --api");

        auto r = eng.synthesize(text, style, steps, seed, dur_scale, forced_frames,
                                nullptr, true, true, "", voice_cap, output_sr, decoder_choice);
        double sec = (double)r.wav_out.size() / (double)r.sample_rate;
        std::printf("[SYNTH] ISA=%s dec=%s %.2fs@%dHz (%d frames) | enc=%.1f dur=%.1f ctx=%.1f dit=%.1f dec=%.1f | TOTAL=%.1f ms (RTF=%.4f, %.1fx RT)\n",
                    eng.ops.K->name, decoder_name(r.used_decoder), sec, r.sample_rate, r.kept_frames,
                    r.enc_ms, r.dur_ms, r.ctx_ms, r.dit_ms, r.dec_ms,
                    r.total_ms, (r.total_ms / 1000.0) / std::max(sec, 1e-6), sec / (r.total_ms / 1000.0));
        if (!out_wav.empty()) {
            write_wav_pcm16(out_wav, r.wav_out.data(), r.wav_out.size(), r.sample_rate);
            std::printf("[SAVED] %s\n", out_wav.c_str());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[ERROR] %s\n", e.what());
        return 1;
    }
}
