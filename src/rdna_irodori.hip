#include "rdna_ird_http.hpp"

#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
  #include <shellapi.h>
#endif

static void print_usage(const char* prog) {
    std::printf(
        "rdna_irodori - Native RDNA 4 / RDNA 3 HIP Irodori-TTS v5-Small Engine (48 kHz)\n"
        "Lossless F16 Mixed-Precision (.rird) + Native FP32 Semantic-DACVAE (.rdac)\n\n"
        "Server Mode:\n"
        "  %s --api --model <model.rird> --codec <codec.rdac> [--voice-wav name=ref.wav | --voice-embed name=spk.safetensors]\n\n"
        "CLI Mode:\n"
        "  %s --model <model.rird> --codec <codec.rdac> --text \"...\" --output out.wav [options]\n\n"
        "Verification Mode:\n"
        "  %s --model <model.rird> --codec <codec.rdac> --verify-gold <gold_dir>\n\n"
        "Options:\n"
        "  --model, -m <file.rird>            Packed RDNA Irodori-TTS model (.rird)\n"
        "  --codec, -c <file.rdac>            Packed FP32 Semantic-DACVAE codec (.rdac)\n"
        "  --ref-wav <file.wav>               Default speaker reference WAV\n"
        "  --ref-embed <file.safetensors>     Default Speaker Inversion .speaker.safetensors\n"
        "  --voice-wav <name=file.wav>        Register named speaker reference WAV (repeatable)\n"
        "  --voice-embed <name=file.st>       Register named Speaker Inversion embedding (repeatable)\n"
        "  --lora-adapter <dir>               Optional PEFT LoRA adapter directory (GPU patched)\n"
        "  --lora-scale <float>               LoRA scale multiplier (default 1.0)\n"
        "  --voice <name>                     Selected voice name\n"
        "  --text, -t <text>                  Japanese text (supports [...] and <whisper>/<soft>/etc.)\n"
        "  --style-caption, -i <text>         Optional style caption / instruction\n"
        "  --voice-caption <text>             Optional voice design caption\n"
        "  --num-steps <int>                  Sampling steps (default 40 RF / 4 MeanFlow)\n"
        "  --seed <uint32>                    Random seed (default 42)\n"
        "  --seconds <float>                  Manual duration in seconds (default 0 = auto)\n"
        "  --duration-scale <float>           Predicted duration multiplier (default 1.0)\n"
        "  --cfg-scale-text / --cfg-scale-speaker / --cfg-scale-style / --cfg-scale-tag <float>\n"
        "  --sway --sway-coeff <float>        Enable Sway timestep schedule\n"
        "  --no-trim-tail                     Disable trailing near-zero latent trim\n"
        "  --output, -o <file.wav>            Output 48 kHz PCM16 WAV path\n"
        "  --api / --serve                    Start OpenAI-compatible HTTP server\n"
        "  --cpu-encoders                     Run ModernBERT on CPU (AVX-512/AVX2) & free startup encoders (~1.54 GiB VRAM saved!)\n"
        "  --cpu-threads <int>                CPU threads for --cpu-encoders (default: min(6, hw_cores))\n"
        "  --host <ip> --port <port>          HTTP bind address (default 127.0.0.1:9890)\n"
        "  --served-model-name <name>         Model ID on /v1/models\n"
        "  --verify-gold <dir>                Run module-by-module SNR parity check vs PyTorch FP32\n",
        prog, prog, prog);
}

static std::vector<std::string> get_utf8_args(int argc, char** argv) {
#ifdef _WIN32
    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (wargv && wargc > 0) {
        std::vector<std::string> out;
        out.reserve((size_t)wargc);
        for (int i = 0; i < wargc; ++i) {
            int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            std::string s;
            if (n > 1) {
                s.resize((size_t)n, '\0');
                int written = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), n, nullptr, nullptr);
                if (written > 1) {
                    s.resize((size_t)(written - 1));
                } else {
                    s.clear();
                }
            }
            out.push_back(std::move(s));
        }
        LocalFree(wargv);
        return out;
    }
#endif
    std::vector<std::string> out;
    for (int i = 0; i < argc; ++i) out.emplace_back(argv[i]);
    return out;
}

int main(int argc, char** argv) {
    try {
        auto args = get_utf8_args(argc, argv);
        if (args.size() <= 1) {
            print_usage(args.empty() ? "rdna_irodori" : args[0].c_str());
            return 0;
        }

        // Auto-select the best discrete RDNA 4 / RDNA 3 GPU (avoids landing on gfx1036 iGPU
        // when HIP_VISIBLE_DEVICES is unset on Ryzen + Radeon desktops).
        int dev = 0;
        int num_devs = 0;
        if (hipGetDeviceCount(&num_devs) == hipSuccess && num_devs > 1) {
            long long best_score = -1;
            for (int d = 0; d < num_devs; ++d) {
                hipDeviceProp_t p{};
                if (hipGetDeviceProperties(&p, d) != hipSuccess) continue;
                std::string arch(p.gcnArchName);
                long long score = (long long)(p.totalGlobalMem / (1024ULL * 1024ULL));
                if (arch.rfind("gfx120", 0) == 0) score += 1000000;
                else if (arch.rfind("gfx1100", 0) == 0 || arch.rfind("gfx1101", 0) == 0 || arch.rfind("gfx1102", 0) == 0) score += 500000;
                else if (arch.rfind("gfx1103", 0) == 0) score += 200000;
                if (!p.integrated) score += 100000;
                if (score > best_score) { best_score = score; dev = d; }
            }
            HIP_CHECK(hipSetDevice(dev));
        }
        // Prevent WDDM 1-core CPU spin-wait (Sacred Invariant from rdna_cosyvoice v1.2!)
        (void)hipSetDeviceFlags(hipDeviceScheduleBlockingSync);

        std::string model_path, codec_path, lora_dir, out_wav = "output.wav";
        std::string verify_gold_dir;
        std::string host = "127.0.0.1", served_model = "Irodori-TTS-v5-Small";
        int port = 9890;
        bool api_mode = false;
        bool cpu_encoders = false;
        int cpu_threads = 0;
        float lora_scale = 1.0f;
        std::string voice_sel;
        std::vector<std::pair<std::string, std::string>> voice_wavs;
        std::vector<std::pair<std::string, std::string>> voice_embeds;

        IrdSynthParams sp;
        bool explicit_steps = false;

        auto need_val = [&](size_t& i, const std::string& flag) -> std::string {
            if (i + 1 >= args.size()) throw std::runtime_error("Missing value for " + flag);
            return args[++i];
        };
        auto parse_float_strict = [](const std::string& s, const std::string& flag) -> float {
            size_t idx = 0;
            float v = std::stof(s, &idx);
            if (idx != s.size() || !std::isfinite(v))
                throw std::runtime_error("Invalid numeric value for " + flag + ": " + s);
            return v;
        };
        auto parse_int_strict = [](const std::string& s, const std::string& flag) -> int {
            size_t idx = 0;
            long long v = std::stoll(s, &idx);
            if (idx != s.size() || v < INT_MIN || v > INT_MAX)
                throw std::runtime_error("Invalid integer value for " + flag + ": " + s);
            return (int)v;
        };
        auto parse_u32_strict = [](const std::string& s, const std::string& flag) -> uint32_t {
            if (s.empty() || s[0] == '-' || s[0] == '+')
                throw std::runtime_error("Invalid unsigned integer for " + flag + ": " + s);
            size_t idx = 0;
            unsigned long long v = std::stoull(s, &idx);
            if (idx != s.size() || v > UINT32_MAX)
                throw std::runtime_error("Invalid uint32 value for " + flag + ": " + s);
            return (uint32_t)v;
        };

        for (size_t i = 1; i < args.size(); ++i) {
            const std::string& a = args[i];
            if (a == "-h" || a == "--help") { print_usage(args[0].c_str()); return 0; }
            else if (a == "--model" || a == "-m") model_path = need_val(i, a);
            else if (a == "--codec" || a == "-c") codec_path = need_val(i, a);
            else if (a == "--ref-wav") voice_wavs.emplace_back("default", need_val(i, a));
            else if (a == "--ref-embed") voice_embeds.emplace_back("default", need_val(i, a));
            else if (a == "--voice-wav") {
                std::string kv = need_val(i, a);
                size_t eq = kv.find('=');
                if (eq == std::string::npos) throw std::runtime_error("--voice-wav expects name=path");
                voice_wavs.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
            } else if (a == "--voice-embed") {
                std::string kv = need_val(i, a);
                size_t eq = kv.find('=');
                if (eq == std::string::npos) throw std::runtime_error("--voice-embed expects name=path");
                voice_embeds.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
            }
            else if (a == "--lora-adapter") lora_dir = need_val(i, a);
            else if (a == "--lora-scale") lora_scale = parse_float_strict(need_val(i, a), a);
            else if (a == "--voice") voice_sel = need_val(i, a);
            else if (a == "--text" || a == "-t") sp.text = need_val(i, a);
            else if (a == "--style-caption" || a == "-i" || a == "--instruction") sp.style_caption = need_val(i, a);
            else if (a == "--voice-caption") sp.voice_caption = need_val(i, a);
            else if (a == "--num-steps") { sp.num_steps = parse_int_strict(need_val(i, a), a); explicit_steps = true; }
            else if (a == "--seed") sp.seed = parse_u32_strict(need_val(i, a), a);
            else if (a == "--seconds") sp.seconds = parse_float_strict(need_val(i, a), a);
            else if (a == "--duration-scale") sp.duration_scale = parse_float_strict(need_val(i, a), a);
            else if (a == "--cfg-scale-text") sp.cfg_scale_text = parse_float_strict(need_val(i, a), a);
            else if (a == "--cfg-scale-speaker") sp.cfg_scale_speaker = parse_float_strict(need_val(i, a), a);
            else if (a == "--cfg-scale-voice") sp.cfg_scale_voice = parse_float_strict(need_val(i, a), a);
            else if (a == "--cfg-scale-style") sp.cfg_scale_style = parse_float_strict(need_val(i, a), a);
            else if (a == "--cfg-scale-tag") sp.cfg_scale_tag = parse_float_strict(need_val(i, a), a);
            else if (a == "--sway") sp.sway_schedule = true;
            else if (a == "--sway-coeff") sp.sway_coeff = parse_float_strict(need_val(i, a), a);
            else if (a == "--no-trim-tail") sp.trim_tail = false;
            else if (a == "--output" || a == "-o") out_wav = need_val(i, a);
            else if (a == "--api" || a == "--serve") api_mode = true;
            else if (a == "--cpu-encoders") cpu_encoders = true;
            else if (a == "--cpu-threads") cpu_threads = parse_int_strict(need_val(i, a), a);
            else if (a == "--host") host = need_val(i, a);
            else if (a == "--port") port = parse_int_strict(need_val(i, a), a);
            else if (a == "--served-model-name") served_model = need_val(i, a);
            else if (a == "--verify-gold") verify_gold_dir = need_val(i, a);
            else throw std::runtime_error("Unknown argument: " + a);
        }

        // Validate CLI numeric bounds
        auto chk_f = [](float v, float lo, float hi, const char* name) {
            if (!std::isfinite(v) || v < lo || v > hi)
                throw std::runtime_error(std::string("Invalid value for ") + name);
        };
        chk_f(lora_scale, 0.0f, 4.0f, "--lora-scale");
        chk_f(sp.seconds, 0.0f, 60.0f, "--seconds");
        chk_f(sp.duration_scale, 0.05f, 10.0f, "--duration-scale");
        chk_f(sp.cfg_scale_text, 0.0f, 30.0f, "--cfg-scale-text");
        chk_f(sp.cfg_scale_speaker, 0.0f, 30.0f, "--cfg-scale-speaker");
        chk_f(sp.cfg_scale_voice, 0.0f, 30.0f, "--cfg-scale-voice");
        chk_f(sp.cfg_scale_style, 0.0f, 30.0f, "--cfg-scale-style");
        chk_f(sp.cfg_scale_tag, 0.0f, 30.0f, "--cfg-scale-tag");
        chk_f(sp.sway_coeff, -10.0f, 10.0f, "--sway-coeff");
        if (explicit_steps && (sp.num_steps < 1 || sp.num_steps > 200))
            throw std::runtime_error("--num-steps must be in 1..200");
        if (cpu_threads < 0 || cpu_threads > 256)
            throw std::runtime_error("--cpu-threads must be in 0..256");
        if (port < 1 || port > 65535)
            throw std::runtime_error("--port must be in 1..65535");

        if (model_path.empty() || codec_path.empty()) {
            throw std::runtime_error("Both --model <file.rird> and --codec <file.rdac> are required.");
        }

        HIP_CHECK(hipGetDevice(&dev));
        hipDeviceProp_t prop{};
        HIP_CHECK(hipGetDeviceProperties(&prop, dev));
        auto t_l0 = std::chrono::steady_clock::now();

        const bool defer_startup = cpu_encoders && verify_gold_dir.empty();
        IrdEngine engine;
        engine.load(model_path, codec_path, lora_dir, lora_scale, cpu_encoders, cpu_threads, defer_startup);
        double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l0).count();
        std::fprintf(stderr, "[rdna_irodori] Loaded on %s in %.1f ms (rird_gpu=%.1f MiB, rird_cpu=%.1f MiB, rdac_gpu=%.1f MiB, ws_gpu=%.1f MiB, mode=%s)\n",
                     prop.name, load_ms,
                     engine.rird.arena_bytes / (1024.0 * 1024.0),
                     engine.rird.cpu_arena_bytes / (1024.0 * 1024.0),
                     engine.rdac.arena_bytes / (1024.0 * 1024.0),
                     (engine.ws_floats * sizeof(float)) / (1024.0 * 1024.0),
                     engine.dit.is_meanflow ? "MeanFlow" : "RF-DiT");

        engine.register_voice_wavs_batch(voice_wavs);
        for (const auto& [name, path] : voice_embeds) {
            const auto& cs = engine.register_voice_embed(name, path);
            std::fprintf(stderr, "[rdna_irodori] Registered Embed voice '%s' (%d spk tokens)\n",
                         name.c_str(), cs.num_tokens);
        }

        if (!verify_gold_dir.empty()) {
            int fails = engine.verify_gold(verify_gold_dir);
            std::printf("[GOLD] SUMMARY: %s (fails=%d)\n", fails == 0 ? "ALL PASSED" : "FAILED", fails);
            return (fails == 0) ? 0 : 2;
        }

        if (cpu_encoders && !defer_startup) {
            size_t freed = engine.release_startup_encoders();
            std::fprintf(stderr, "[rdna_irodori] Released startup encoders (%.1f MiB freed -> resident GPU weights=%.1f MiB)\n",
                         freed / (1024.0 * 1024.0), engine.gpu_weights_bytes() / (1024.0 * 1024.0));
        } else {
            size_t pruned = engine.lora.prune_speaker_targets();
            if (pruned > 0) {
                std::fprintf(stderr, "[rdna_irodori] Pruned %zu cached startup speaker_encoder LoRA target(s) from runtime switcher\n", pruned);
            }
        }

        if (api_mode) {
            double warm_ms = engine.warmup_api();
            std::fprintf(stderr, "[rdna_irodori] API GPU warmup finished in %.1f ms\n", warm_ms);
            std::fflush(stderr);
            return ird_http::run_server(engine, host, port, served_model);
        }

        if (sp.text.empty()) throw std::runtime_error("--text is required in CLI mode.");
        if (!explicit_steps) sp.num_steps = engine.dit.is_meanflow ? 4 : 40;

        IrdSynthTimings tm{};
        auto wav = engine.synthesize(sp, voice_sel, &tm);
        ird_save_wav_pcm16(out_wav, wav.data(), wav.size(), 48000);
        std::printf("[OK] Wrote %s (48000Hz, %.2fs, %zu samples) | tok=%.1fms enc=%.1fms dur=%.1fms dit=%.1fms dec=%.1fms total=%.1fms (RTF=%.3f)\n",
                    out_wav.c_str(), tm.audio_sec, wav.size(),
                    tm.tok_ms, tm.enc_ms, tm.dur_ms, tm.dit_ms, tm.dec_ms, tm.total_ms,
                    (tm.total_ms / 1000.0) / std::max(tm.audio_sec, 1e-6));
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[ERROR] %s\n", ex.what());
        return 1;
    }
}
