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
static std::vector<T> read_bin(const std::string& path) {
    std::ifstream f(utf8_to_fs_path(path), std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open binary file: " + path);
    size_t bytes = (size_t)f.tellg();
    f.seekg(0);
    std::vector<T> v(bytes / sizeof(T));
    f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)bytes);
    return v;
}

struct ParityMetrics {
    double snr_db = 0.0;
    double max_abs = 0.0;
    double cos_sim = 0.0;
};

static ParityMetrics calc_parity(const float* got, const float* ref, size_t n) {
    double sig = 0.0, err = 0.0, dot = 0.0, ng = 0.0, nr = 0.0, mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double g = got[i], r = ref[i], d = g - r;
        sig += r * r;
        err += d * d;
        dot += g * r;
        ng  += g * g;
        nr  += r * r;
        mx   = std::max(mx, std::abs(d));
    }
    ParityMetrics m;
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

    std::string default_ref_key;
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
            int T_lat = (int)(ref_lat.size() / 32);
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
    }

    void set_reference_latent(const std::string& lat_path) {
        std::lock_guard<std::mutex> lk(synth_mtx);
        (void)get_or_load_speaker_locked(lat_path, true);
        default_ref_key = lat_path;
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
                           int output_sr = 0, const std::string& decoder_req = "") {
        std::lock_guard<std::mutex> lk(synth_mtx);
        SynthResult res;
        DecoderChoice dec_sel = resolve_decoder(decoder_req);
        int native_sr = (dec_sel == DecoderChoice::Dacvae48k) ? 48000 : 24000;
        res.used_decoder = dec_sel;
        res.sample_rate  = (output_sr == 24000 || output_sr == 48000) ? output_sr : native_sr;
        double t_start = now_ms();

        // 0. Resolve speaker (default or dynamic voice override via LRU cache)
        const std::string& ref_sel = !voice_key.empty() ? voice_key : default_ref_key;
        const SpeakerCacheEntry* spk_e = nullptr;
        if (!ref_sel.empty() && ref_sel != "none" && ref_sel != "default") {
            spk_e = get_or_load_speaker_locked(ref_sel, false);
        } else if (!default_ref_key.empty() && ref_sel != "none") {
            spk_e = get_or_load_speaker_locked(default_ref_key, false);
        }

        // 1. Normalize & Tokenize
        double t0 = now_ms();
        std::string norm_text = ird_tok::normalize_text(raw_text, true);
        auto text_ids = tokenizer.encode(norm_text, true);
        int St = (int)text_ids.size();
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

        // 6. Tail trim + selected 100% FP32 Decoder (fast24k OR dacvae48k) + optional SR conversion
        t0 = now_ms();
        int kept = res.target_frames;
        if (apply_trim) {
            int flat = MeanFlowDitCpu::find_flattening_point(lat_out.data(), res.target_frames);
            if (flat > 0 && flat < kept) kept = flat;
        }
        res.kept_frames = kept;
        std::vector<float> wav_native;
        if (dec_sel == DecoderChoice::Dacvae48k) {
            dac_dec48.decode(ops, lat_out.data(), res.target_frames, wav_native);
            if (kept < res.target_frames) {
                wav_native.resize((size_t)kept * DacvaeDecoder48kCpu::HOP_LENGTH);
            }
        } else {
            lfm_dec.decode(ops, lat_out.data(), res.target_frames, wav_native);
            if (kept < res.target_frames) {
                wav_native.resize((size_t)kept * LfmFastDecoderCpu::SPF);
            }
        }
        if (res.sample_rate != native_sr) {
            res.wav_out = resample_sinc(wav_native, native_sr, res.sample_rate);
        } else {
            res.wav_out.swap(wav_native);
        }
        float pk = 0.0f;
        for (float v : res.wav_out) pk = std::max(pk, std::abs(v));
        res.raw_peak = pk;
        if (apply_limiter && dec_sel == DecoderChoice::Fast24k) soft_clip_limiter(res.wav_out, 0.95f);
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
        auto g_wav    = read_bin<float>(gold_dir + "/case01_lfm_wav_raw.f32");

        int St = (int)g_ids.size();
        int T_ref = (int)(g_reflat.size() / 32);
        int Ss = (int)(g_spk.size() / 768);
        int S_lat = (int)(g_noise.size() / 32);

        std::string case01_text = u8"おはよう、指揮官。今日もいい天気ですね。温かい紅茶を淹れておきましたから、少し休憩しましょうか。";
        auto got_ids = tokenizer.encode(ird_tok::normalize_text(case01_text, true), true);
        bool tok_ok = (got_ids == g_ids);
        std::printf("[0. Tokenizer]    len=%zu vs gold=%zu -> %s\n", got_ids.size(), g_ids.size(), tok_ok ? "EXACT MATCH" : "MISMATCH!");

        if (!ref_wav.empty()) {
            double t0 = now_ms();
            int sr = 0;
            auto w = load_wav_mono(ref_wav, sr, max_ref_sec);
            if (sr != 48000) w = resample_sinc(w, sr, 48000);
            normalize_lufs_bs1770(w, 48000, -16.0f);
            int got_T = 0;
            auto got_lat = dac_enc.encode_48k(ops, w, got_T);
            double dt = now_ms() - t0;
            if (got_T == T_ref) {
                auto pm = calc_parity(got_lat.data(), g_reflat.data(), g_reflat.size());
                std::printf("[1. DACVAE Enc]   T=%d | SNR=%6.2f dB | max=%.5f | cos=%.6f | %.1f ms\n",
                            got_T, pm.snr_db, pm.max_abs, pm.cos_sim, dt);
            } else {
                std::printf("[1. DACVAE Enc]   T=%d vs gold=%d | %.1f ms\n", got_T, T_ref, dt);
            }
        }

        double t0 = now_ms();
        std::vector<float> got_mb;
        text_mb.forward(ops, g_ids, got_mb);
        double t_mb = now_ms() - t0;
        auto pm_mb = calc_parity(got_mb.data(), g_mb.data(), g_mb.size());
        std::printf("[2. ModernBERT]   SNR=%6.2f dB | max=%.5f | cos=%.6f | %.1f ms\n",
                    pm_mb.snr_db, pm_mb.max_abs, pm_mb.cos_sim, t_mb);

        t0 = now_ms();
        std::vector<float> got_txt;
        text_proj.forward(ops, got_mb.data(), St, got_txt);
        double t_tp = now_ms() - t0;
        auto pm_txt = calc_parity(got_txt.data(), g_txt.data(), g_txt.size());
        std::printf("[3. TextProj]     SNR=%6.2f dB | max=%.5f | cos=%.6f | %.1f ms\n",
                    pm_txt.snr_db, pm_txt.max_abs, pm_txt.cos_sim, t_tp);

        t0 = now_ms();
        std::vector<float> got_spk;
        int got_ss = spk_enc.forward(ops, g_reflat.data(), T_ref, true, got_spk);
        double t_spk = now_ms() - t0;
        auto pm_spk = calc_parity(got_spk.data(), g_spk.data(), g_spk.size());
        std::printf("[4. SpeakerEnc]   Ss=%d (gold=%d) | SNR=%6.2f dB | max=%.5f | cos=%.6f | %.1f ms\n",
                    got_ss, Ss, pm_spk.snr_db, pm_spk.max_abs, pm_spk.cos_sim, t_spk);

        t0 = now_ms();
        float pred_f = dur_pred.predict_frames(ops, g_ids, got_txt.data(), got_spk.data(), nullptr, nullptr);
        double t_dur = now_ms() - t0;
        std::printf("[5. DurationPred] pred=%.2f frames (round=%d vs gold=%d) | %.1f ms\n",
                    pred_f, (int)std::lrintf(pred_f), S_lat, t_dur);

        t0 = now_ms();
        MeanFlowDitCpu::ContextKV ctx;
        dit.project_context(ops, got_txt.data(), St, got_spk.data(), got_ss, nullptr, 0, ctx);
        double t_ctx = now_ms() - t0;

        t0 = now_ms();
        std::vector<float> got_lat, got_v0;
        dit.sample_euler(ops, g_noise.data(), S_lat, 4, ctx, got_lat, &got_v0);
        double t_dit = now_ms() - t0;

        auto pm_v0  = calc_parity(got_v0.data(),  g_v0.data(),  g_v0.size());
        auto pm_lat = calc_parity(got_lat.data(), g_lat.data(), g_lat.size());
        std::printf("[6a. DiT Step0 v] SNR=%6.2f dB | max=%.5f | cos=%.6f\n", pm_v0.snr_db, pm_v0.max_abs, pm_v0.cos_sim);
        std::printf("[6b. DiT 4-Step]  SNR=%6.2f dB | max=%.5f | cos=%.6f | ctx=%.1f ms + dit4=%.1f ms\n",
                    pm_lat.snr_db, pm_lat.max_abs, pm_lat.cos_sim, t_ctx, t_dit);

        t0 = now_ms();
        std::vector<float> got_wav_gold;
        lfm_dec.decode(ops, g_lat.data(), S_lat, got_wav_gold);
        double t_dec_gold = now_ms() - t0;
        auto pm_dec = calc_parity(got_wav_gold.data(), g_wav.data(), std::min(got_wav_gold.size(), g_wav.size()));
        std::printf("[7a. LFM Dec(G)]  SNR=%6.2f dB | max=%.6f | cos=%.7f | %.1f ms (%.2fs audio!)\n",
                    pm_dec.snr_db, pm_dec.max_abs, pm_dec.cos_sim, t_dec_gold, (double)got_wav_gold.size() / 24000.0);

        t0 = now_ms();
        std::vector<float> got_wav_e2e;
        lfm_dec.decode(ops, got_lat.data(), S_lat, got_wav_e2e);
        double t_dec_e2e = now_ms() - t0;
        auto pm_e2e = calc_parity(got_wav_e2e.data(), g_wav.data(), std::min(got_wav_e2e.size(), g_wav.size()));
        std::printf("[7b. E2E Audio]   SNR=%6.2f dB | max=%.5f | cos=%.6f | dec=%.1f ms\n",
                    pm_e2e.snr_db, pm_e2e.max_abs, pm_e2e.cos_sim, t_dec_e2e);

        bool dac48_ok = true;
        if (has_dacvae48k) {
            std::string g48_path = gold_dir + "/case01_dacvae48k_wav_raw.f32";
            if (std::filesystem::exists(utf8_to_fs_path(g48_path))) {
                auto g_wav48 = read_bin<float>(g48_path);
                t0 = now_ms();
                std::vector<float> got_wav48;
                dac_dec48.decode(ops, g_lat.data(), S_lat, got_wav48);
                double t_dec48 = now_ms() - t0;
                auto pm_d48 = calc_parity(got_wav48.data(), g_wav48.data(), std::min(got_wav48.size(), g_wav48.size()));
                std::printf("[7c. DACVAE48(G)] SNR=%6.2f dB | max=%.6f | cos=%.7f | %.1f ms (%.2fs@48k!)\n",
                            pm_d48.snr_db, pm_d48.max_abs, pm_d48.cos_sim, t_dec48, (double)got_wav48.size() / 48000.0);
                dac48_ok = (pm_d48.snr_db > 90.0);
            }
        }

        double steady_total = t_mb + t_tp + t_dur + t_ctx + t_dit + t_dec_e2e;
        double audio_sec = (double)got_wav_e2e.size() / 24000.0;
        std::printf("[SUMMARY] ISA=%s Cached-Spk E2E (%.2fs): enc=%.1f + dur=%.1f + ctx=%.1f + dit4=%.1f + dec=%.1f = %.1f ms (RTF=%.4f, %.1fx RT) | RSS=%.1f MiB\n",
                    ops.K->name, audio_sec, t_mb + t_tp, t_dur, t_ctx, t_dit, t_dec_e2e,
                    steady_total, (steady_total / 1000.0) / audio_sec, audio_sec / (steady_total / 1000.0), get_rss_mib());

        if (!out_wav.empty()) {
            soft_clip_limiter(got_wav_e2e, 0.95f);
            write_wav_pcm16(out_wav, got_wav_e2e.data(), got_wav_e2e.size(), 24000);
            std::printf("[SAVED] %s\n", out_wav.c_str());
        }
        double min_lat_snr = (model_store.quant_mode == 0) ? 18.0 : 15.0;
        double min_v0_snr  = (model_store.quant_mode == 0) ? 24.0 : 20.0;
        return (tok_ok && pm_dec.snr_db > 70.0 && dac48_ok && pm_v0.snr_db > min_v0_snr && pm_lat.snr_db > min_lat_snr) ? 0 : 1;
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
                int ulen = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
                std::string s((size_t)std::max(0, ulen - 1), '\0');
                if (ulen > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), ulen - 1, nullptr, nullptr);
                args_utf8.push_back(std::move(s));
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
                        req.voice, req.voice_caption, use_sr, use_dec);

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
                    resp.error = e.what();
                    std::fprintf(stderr, "[API 400] %s\n", e.what());
                    std::fflush(stderr);
                } catch (const std::exception& e) {
                    resp.status = 500;
                    resp.error = e.what();
                    std::fprintf(stderr, "[API 500] %s\n", e.what());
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
