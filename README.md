# Irodori-RDNA-HIP (`v1.1` GPU + `v2.3.1` Pure-CPU DualCodec)

> Standalone native **AMD RDNA 4 / RDNA 3 HIP** (`rdna_irodori.exe` v1.1) **and** **Universal Multi-ISA Pure-CPU** (`irodori_cpu.exe` v2.3.1, **0 MiB GPU VRAM**, zero external DLLs) inference engines for **[Aratako/Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)** / **[Irodori-TTS-v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF)** (4-step MeanFlow), **[Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)** (48 kHz), and **[Semantic-DACVAE-Japanese-32dim-Fast-Decoder](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder)** (24 kHz). Zero Python runtime dependency, OpenAI-compatible non-blocking HTTP API.
>
> **繁體中文簡介**：本倉庫同時收錄兩套免 Python 執行環境的 **Irodori-TTS v5-Small 日文表現力語音合成**原生推論引擎（本次為純執行檔升級，既有 `.rird`／`.rdac`／`.icpu`／`.ilfm` 權重 100% 相容免重新下載）：
> 1. **GPU 版（`rdna_irodori.exe` v1.1，AMD RDNA 4 / RDNA 3 Windows ROCm 10.2 HIP）**：無損 F16 `.rird`＋100% FP32 48 kHz `.rdac`，開啟 `--cpu-encoders` 在 RX 9070 上僅佔 **`~1.80 GiB` 獨立顯存**。v1.1 修復 P0 UAF、導入反向 `find_flattening_point`＋5 ms 餘弦淡出、基底不可變 `4×16 MiB` 打包 LoRA 環、融合 `Wi+GeGLU-erf`＋`text_lru`、`bucket4/8` 16 槽 `DitGraphLru`、DACVAE 常駐 HIP Graph＋`.c1` 偏置融合，以及 `/healthz` 連線隔離＋SPSC 串流佇列＋`Expect: 100-continue`＋`seconds <= 60.0` 校驗。
> 2. **純 CPU 雙解碼器版（`irodori_cpu.exe` v2.3.1 DualCodec，0 MiB GPU VRAM、零外部 DLL）**：5 層 x86-64 ISA 嚴格隔離（含連結後最終 EXE 原始 VEX/EVEX COMDAT 稽核）、4 步 MeanFlow（Group-80 INT8 DiT / BF16 + FP32 SDPA Q/K + FP32 SpeakerEnc + Blackman-Harris-32 重取樣器）與統一容器 `Irodori_DualCodec_F32.ilfm` 動態切換 `fast24k` / `dacvae48k`。v2.3.1 加入 HTTP `voice` 白名單＋caption 上限＋worker 例外隔離、POSIX `mmap()` 4096B 對齊與容器邊界／dtype 校驗、`AdaLN` 199.2 MiB 快取、AVX-512 `w13 6×(16+16)` 零溢位核心、融合 `AdaLN+pack_a`＋向量化 RoPE、ModernBERT 並行融合，以及 DualCodec `RF_PAD=36/10` 預截斷與 `48k→24k` 限幅器。

---

## Paired Links / 雙向資源連結

| Resource | Link | What's Inside |
|---|---|---|
| **Pre-Packed Weights & Portable Binaries (Hugging Face)** | [`Roland2531/Irodori-TTS-v5-Small-RDNA-HIP`](https://huggingface.co/Roland2531/Irodori-TTS-v5-Small-RDNA-HIP) | **GPU**: `Irodori_v5_Small_RDNA_F16.rird` (`2.30 GiB`) + `Semantic_DACVAE_JA_32d_F32.rdac` (`353.6 MiB`) + `bin/rdna_irodori.exe` (`2.60 MiB`, v1.1) + ROCm 10.2 portable ZIP (`214.40 MiB`)<br>**CPU (`cpu/`)**: `Irodori_DualCodec_F32.ilfm` (`388.91 MiB`) + `Irodori_v5_Small_MF_INT8_DIT.icpu` (`2.35 GiB`) + `Irodori_v5_Small_MF_BF16.icpu` (`2.49 GiB`) + `irodori_cpu.exe` (`1.54 MiB`, v2.3.1) + standalone ZIP (`651.7 KiB`) |
| **GPU RDNA 4/3 Release (GitHub Releases — Latest)** | [`Irodori-RDNA-HIP v1.1`](https://github.com/ruina37520198-a11y/Irodori-RDNA-HIP/releases/tag/v1.1) | Self-contained `rdna_irodori-v1.1-win64-rocm10.2-gfx1201.zip` (`214.40 MiB`, 6-arch fat binary `rdna_irodori.exe` + all 7 matched ROCm 10.2 DLLs + kernel libraries + AMD licenses) + `SHA256SUMS.txt` |
| **Pure-CPU DualCodec Release (GitHub Releases)** | [`Irodori-CPU v2.3.1 DualCodec`](https://github.com/ruina37520198-a11y/Irodori-RDNA-HIP/releases/tag/cpu-v2.3.1-dualcodec) | Standalone `irodori_cpu-v2.3.1-dualcodec-win64.zip` (`651.7 KiB`, **zero external DLLs**) + `irodori_cpu.exe` + `start_api.ps1` + `cpu/SHA256SUMS.txt` |
| **Source Code & Packers (GitHub)** | [`ruina37520198-a11y/Irodori-RDNA-HIP`](https://github.com/ruina37520198-a11y/Irodori-RDNA-HIP) | GPU HIP/C++20 source (`src/`), Pure-CPU multi-ISA C++20 source (`cpu/src/`), packers, build scripts, and FP32 PyTorch gold verification harnesses |

---

## GPU Engine: Key Architecture Highlights (`src/`, `rdna_irodori.exe` v1.1)

### What's New in GPU HIP `v1.1` (100% Weight-Compatible with v1.0 `.rird` / `.rdac`)
- **P0 Memory-Safety Fix**: Resolved use-after-free (UAF) lifecycle hazard and tightened tensor metadata / buffer placement validation.
- **Tail-Trim Audio Polish**: Backward `find_flattening_point` tail detection combined with a smooth **5 ms (240-sample @ 48 kHz) raised-cosine fade-out** to remove hard-cut clicks cleanly.
- **Immutable-Base `4×16 MiB` Packed LoRA Ring**: Dynamic Host-RAM PEFT LoRA hot-scaling (`--lora-adapter` / per-request `lora_scale`) keeps base GPU weights strictly immutable via a `4×16 MiB` packed staging ring with transactional rollback on errors (`0 MiB` permanent LoRA VRAM).
- **Accelerated `--cpu-encoders` Path**: Fused AVX-512 / AVX2 `Wi + GeGLU-erf` ModernBERT kernels plus a **16-slot `text_lru` cache** paired with the 8-slot `style_caption` LRU cache.
- **Persistent HIP Graphs & DACVAE Fusion**:
  - `bucket4` (latent) / `bucket8` (context) length bucketing backed by a **16-slot `DitGraphLru`** persistent cross-request 1-step DiT HIP Graph cache.
  - Persistent FP32 **DACVAE chunk HIP Graphs** (`MAX_DEC_GRAPHS = 4`) plus fused multi-bias + Snake1d kernels that eliminate separate `.c1` bias passes (~330 MiB/chunk DRAM traffic saved while staying 100% FP32).
- **Hardened Non-Blocking HTTP Server**:
  - Isolated `/healthz`, `/v1/models`, and `OPTIONS` handling (`MAX_TOTAL_CONNS = 32` with an isolated 8-slot synthesis queue strictly for `/v1/audio/speech`).
  - Bounded per-request **SPSC streaming chunk queue** decoupling slow TCP `send_all()` from GPU synthesis.
  - Full HTTP/1.1 `Expect: 100-continue` support and strict `seconds <= 60.0` duration bounds validation.

### Core GPU Architecture Foundation
- **Lossless Mixed-Precision `.rird` + Sacred 100% FP32 `.rdac` Vocoder**:
  - `Irodori_v5_Small_RDNA_F16.rird` embeds the binary Unigram tokenizer (`102,414` vocab incl. all 14 verbatim scoped tags: `<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>`, `<forceful>` and closers), stores large 2D Transformer matrices (`rows*cols >= 4096`) in FP16, and keeps all 1D norms/biases, conditioning MLPs, AdaLN projections, projectors, and `duration_predictor` heads in native **FP32**.
  - `Semantic_DACVAE_JA_32d_F32.rdac` folds WeightNorm and Snake1d `inv_alpha` in FP64→FP32, strips dead watermark branches, and runs **100% FP32** channel-last `Conv1d` / zero-atomic `ConvTranspose1d` with overlap-discard streaming (`FIRST_CHUNK_LAT = 18` = `0.72 s` first chunk, `CHUNK_LAT = 36`, `PAD = 10 > 7.14` receptive field).
- **Ultra-Low VRAM (`~1.80 GiB` Dedicated VRAM on RX 9070 under `--cpu-encoders`)**:
  - Runs ModernBERT-ja-310M text/caption encoders in Host RAM via runtime-dispatched AVX-512 / AVX2, skips unused `prefix_encoder`, and shares one unified `152 MiB` GPU workspace (`BASE_WS_FLOATS = 38M`) across DiT, DACVAE, and startup reference encoders.
- **Turbo RF-DiT**: 4-warp (`64 Q/CTA`) RDNA 4/3 FP16 WMMA FlashAttention-2 with fused Sigmoid gate and uniform `__ballot` 32-key CFG mask-skipping; auto-selects the highest-tier discrete RDNA GPU when `HIP_VISIBLE_DEVICES` is unset and uses `hipDeviceScheduleBlockingSync` to prevent Windows WDDM spin-wait.

---

## Pure-CPU DualCodec Engine (`cpu/`, `irodori_cpu.exe` v2.3.1)

See [`cpu/README.md`](cpu/README.md) for full CLI / HTTP documentation. Existing v2.3 `.icpu` and `.ilfm` weights are 100% compatible with v2.3.1 (binary-only upgrade!).

### What's New in Pure-CPU `v2.3.1`
- **Security & Robustness Hardening**:
  - HTTP `POST /v1/audio/speech` enforces strict `--voice` preset whitelist (prevents arbitrary path traversal via `voice`), enforces caption byte/token caps on `style_caption` / `voice_caption`, and contains worker exceptions cleanly.
  - POSIX `mmap()` 4096B page-alignment safety plus comprehensive `.icpu`, `.ilfm`, and WAV header bounds, shape, and dtype validation.
- **Kernel & Pipeline Optimizations**:
  - **199.2 MiB `AdaLN` Cache**: Reuses precomputed AdaLN projections across steps/utterances.
  - **AVX-512 `w13 6×(16+16)` Zero-Spill SwiGLU** (27 ZMM, -33.3% W13 L2→L1D bandwidth vs 4×) + **Fused `AdaLN + pack_a`** + **Vectorized RoPE**.
  - **Parallel / Fused ModernBERT**: Fused QKV split + SIMD split-half RoPE + packed K-tile and multi-threaded encoder passes.
  - **DualCodec `RF_PAD=36/10` Pre-Truncation + `48k→24k` Limiter**: Pre-truncates tail-trimmed latents to `kept + RF_PAD` (`36` for `fast24k`, `10` for `dacvae48k`) before decoding, plus clean peak limiting on `48k→24k` output.
  - **Final-EXE Raw VEX/EVEX COMDAT Audit (`cpu/src/build.ps1`)**: Audits the final linked `irodori_cpu.exe` + linker `.map` for raw VEX (`c4`/`c5`) and EVEX (`62`) prefix bytes across all text symbols (preventing COMDAT SIMD leaks into base/scalar code) and enforces AVX-512 zero-spill gates.

### v2.3 Quality & Architecture Foundation
- **Zero-Collapse Group-80 INT8 Quantization (Eliminates 24 kHz INT8 Vocal Tremor)**:
  - DiT MLP (`w13`, `w2`) uses zero-calibration **Group-K=80 (`DTYPE_I8_G80_PACK`) W8A8** while DiT Attention (`wqkvg`, `wo`, `wk_*`, `wv_*`) stays **BF16** (`0/16` seeds collapsing `<18 dB`; `+6.67 dB` end-to-end 24 kHz SNR vs v2.2; `2.48×` lower Log-STFT error).
- **Full FP32 DiT FlashAttention Q/K + FP32 `SpeakerEnc` + Blackman-Harris-32 Resampler**:
  - Full FP32 Q/K in zero-spill 6-row FlashAttention (`32.2 dB` BF16 8-seed parity vs PyTorch FP32), native FP32 `SpeakerEnc` (`>110 dB` speaker timbre parity, `0 ms` runtime overhead via 4-slot LRU), and 4-term Blackman-Harris-32 Sinc resampler (`132.3 dB` stopband rejection).
- **Unified DualCodec Container (`Irodori_DualCodec_F32.ilfm`, `388.91 MiB`, 100% FP32)**:
  - Single 64-byte aligned mmap container packing the shared 48 kHz encoder, **24 kHz LFM Fast-Decoder (`fast24k`)**, and **48 kHz Semantic-DACVAE decoder (`dacvae48k`)** with zero-fault demand paging (`0 MiB` GPU VRAM) and per-request HTTP switching (`X-Irodori-Decoder`, `X-Audio-Sample-Rate`).
- **5-Tier Strict ISA-Isolated Multi-TU Build (Zero External DLLs)**:
  - `AVX512_FULL` → `AVX512_VNNI` → `AVX2_VNNI` (VEX `vpdpbusd`, 0 EVEX) → `AVX2_FMA` → `SCALAR`; links only standard Windows system DLLs (`KERNEL32.dll`, `WS2_32.dll`, `Normaliz.dll`, `SHELL32.dll`).

### Verified Baseline Benchmarks

#### Pure-CPU Baseline (v2.3 weights on AMD Ryzen 7 9800X3D, Windows 11 x64, 0 MiB VRAM)

| Mode (`12 threads`, `9.92 s` warm `01_daily`) | Total Time (RT Speedup) | Decoder Time | Short (`2.60 s`) | Physical RAM (RSS) |
|---|---:|---:|---:|---:|
| **INT8 (G=80) + `fast24k` (`AVX512_FULL`)** | **`185.6 ms` (`53.5× RT`)** | `14.2 ms` | **`71.3 ms`** | **`1516.8 MiB`** |
| **BF16 + `fast24k` (`AVX512_FULL`)** | **`227.1–235.3 ms` (`42.2–43.7× RT`)** | `14.9 ms` | **`86.1 ms`** | `1663.4 MiB` |
| **INT8 (G=80) + `fast24k` (`AVX2_VNNI`)** | **`455.8 ms` (`21.8× RT`)** | `22.9 ms` | **`159.0 ms`** | `1516.8 MiB` |
| **INT8 (G=80) + `dacvae48k` (`AVX512_FULL`)** | **`1156.2 ms` (`8.6× RT`)** | `983.4 ms` | **`297.8 ms`** | `1731.8 MiB` |
| **BF16 + `dacvae48k` (`AVX512_FULL`)** | **`1178.9 ms` (`8.4× RT`)** | `966.0 ms` | **`319.2 ms`** | `1877.9 MiB` |
| **INT8 (G=80) + `dacvae48k` (`AVX2_FMA`)** | `2188.8 ms` (`4.5× RT`) | `1577.6 ms` | `553.8 ms` | `1725.4 MiB` |
| Reference: PyTorch CPU FP32 (48 kHz decode only, no watermark) | — | `2148.4 ms` | — | — |

- **PyTorch FP32 Gold Parity (`--verify-gold`, ALL 5 ISA tiers `EXIT=0`)**:
  - `LFM Fast-Decoder (24 kHz)`: **`113.88 dB`** (`AVX512_FULL`) / **`113.80 dB`** (`AVX2_FMA`), `cos = 1.0000000`.
  - `Semantic-DACVAE (48 kHz)`: **`117.03 dB`** (`AVX512_FULL` & `AVX2_FMA`), `cos = 1.0000000`.

#### GPU Baseline (AMD Radeon RX 9070 `gfx1201`, Windows ROCm 10.2)

| Module (`--verify-gold`, `11/11` PASS) | Measured SNR vs PyTorch FP32 |
|---|---:|
| Semantic-DACVAE Encode | **`98.77 dB`** |
| ModernBERT-ja-310M Text Encoder | **`71.36 dB`** |
| RF-DiT Step-0 Velocity | **`65.14 dB`** |
| RF-DiT 40-Step Full CFG Latent | **`47.65 dB`** |
| Semantic-DACVAE 48 kHz Decode | **`114.24 dB`** |
| Baseline Warm E2E Speed (`13.84 s` 48 kHz audio, 40 steps) | **`655.7 ms` (`RTF = 0.047`, `~21×` real-time)** |
| Dedicated VRAM (`--cpu-encoders`) | **`~1.80 GiB`** |

---

## Hardware Verification Scope / 硬體實測範圍

- **GPU Engine (`rdna_irodori.exe` v1.1)**:
  - **Hardware-verified**: **AMD Radeon RX 9070 (`gfx1201`)** on Windows 11 x64 WDDM + ROCm 10.2.
  - **Compile & Zero-Spill ISA-audited only** (not physically hardware-tested): `gfx1200` (RDNA 4) and `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103` (RDNA 3) — all 6 architectures pass `src/build.ps1 -AuditArchs` with `VGPR_Spill = 0`, `SGPR_Spill = 0`.
- **Pure-CPU Engine (`irodori_cpu.exe` v2.3.1)**:
  - **Hardware-verified**: **AMD Ryzen 7 9800X3D** on Windows 11 x64 across all 5 runtime ISA tiers (`AVX512_FULL`, `AVX512_VNNI`, `AVX2_VNNI`, `AVX2_FMA`, `SCALAR`) via `--isa` override + automated per-TU and final-EXE COMDAT VEX/EVEX audits.

---

## Quickstart (Windows x64)

### GPU Edition (`rdna_irodori.exe` v1.1)

1. Extract `rdna_irodori-v1.1-win64-rocm10.2-gfx1201.zip` (zero external ROCm SDK installation required).
2. Download `Irodori_v5_Small_RDNA_F16.rird` and `Semantic_DACVAE_JA_32d_F32.rdac` from [`Roland2531/Irodori-TTS-v5-Small-RDNA-HIP`](https://huggingface.co/Roland2531/Irodori-TTS-v5-Small-RDNA-HIP).
3. Run CLI synthesis or launch the OpenAI-compatible HTTP server:

```powershell
# CLI synthesis (with a clean native 44.1/48 kHz speaker reference WAV)
.\rdna_irodori.exe `
  --model .\Irodori_v5_Small_RDNA_F16.rird `
  --codec .\Semantic_DACVAE_JA_32d_F32.rdac `
  --ref-wav .\ref_48k.wav `
  --text "[cheerful, bright]こんにちは！ネイティブRDNA HIPエンジンで生成した音声です。" `
  --num-steps 30 --cpu-encoders `
  --output .\out.wav

# Resident OpenAI-compatible HTTP server (~1.80 GiB Dedicated VRAM)
.\rdna_irodori.exe --api --host 127.0.0.1 --port 9890 `
  --model .\Irodori_v5_Small_RDNA_F16.rird `
  --codec .\Semantic_DACVAE_JA_32d_F32.rdac `
  --voice-wav default=.\ref_48k.wav `
  --cpu-encoders
```

```bash
# Call POST /v1/audio/speech
curl http://127.0.0.1:9890/v1/audio/speech -H "Content-Type: application/json" -d '{
    "model": "Irodori-TTS-v5-Small",
    "voice": "default",
    "input": "[gentle, warm]おかえりなさい。今日も一日、本当にお疲れさまでした。",
    "num_steps": 30,
    "response_format": "wav"
  }' --output reply.wav
```

> **Reference Audio Best Practice (48 kHz Bandwidth Invariant)**: Always provide a **native 44.1 kHz or 48 kHz** clean speaker reference WAV. Feeding a 24 kHz downsampled reference WAV (which has a 12 kHz brickwall cutoff) causes the 48 kHz DiT + DACVAE pipeline to reproduce the 12 kHz cutoff and expose 8–12 kHz upsampler harmonics (`300 Hz` comb); using a native 44.1/48 kHz master eliminates this completely without modifying CFG scales.

### Pure-CPU DualCodec Edition (`irodori_cpu.exe` v2.3.1)

1. Extract `irodori_cpu-v2.3.1-dualcodec-win64.zip` from Releases.
2. Download `cpu/Irodori_DualCodec_F32.ilfm` and `cpu/Irodori_v5_Small_MF_INT8_DIT.icpu` (and/or `_BF16.icpu`) from [`Roland2531/Irodori-TTS-v5-Small-RDNA-HIP`](https://huggingface.co/Roland2531/Irodori-TTS-v5-Small-RDNA-HIP) into `weights\`.
3. Launch the non-blocking OpenAI-compatible HTTP server or run CLI synthesis:

```powershell
# Launch HTTP API (defaults to INT8 + fast24k; switchable per request!)
.\start_api.ps1 -Model int8 -Decoder fast24k -RefWav .\ref_48k.wav

# Dynamic per-request switching on the same server (24 kHz fast vs 48 kHz studio)
curl http://127.0.0.1:8099/v1/audio/speech -H "Content-Type: application/json" `
  -d '{"input":"指揮官、おかえりなさい！","decoder":"fast24k","seed":42}' --output fast_24k.wav
curl http://127.0.0.1:8099/v1/audio/speech -H "Content-Type: application/json" `
  -d '{"input":"指揮官、おかえりなさい！","decoder":"dacvae48k","seed":42}' --output studio_48k.wav
```

---

## Packing Weights & Building from Source

```powershell
# GPU: Pack upstream Aratako/Irodori-TTS-v5-Small (.rird) & Semantic-DACVAE (.rdac)
python src\pack_irodori_rdna.py --model-dir path\to\Irodori-TTS-v5-Small --output Irodori_v5_Small_RDNA_F16.rird --mode f16
python src\pack_dacvae_rdna.py --weights path\to\Semantic-DACVAE-Japanese-32dim\weights.pth --output Semantic_DACVAE_JA_32d_F32.rdac

# GPU: Build 6-arch fat binary + zero-spill ISA audit (ROCm 10.2 LLVM SDK)
powershell -NoProfile -ExecutionPolicy Bypass -File src\build.ps1 -RocmRoot "C:\Path\To\ROCm10.2\_rocm_sdk_devel" -AuditArchs

# CPU: Pack 4-step MeanFlow (.icpu) + DualCodec 24k/48k (.ilfm)
python cpu\src\pack_irodori_cpu.py `
  --mf-src path\to\Irodori-TTS-v5-Small-MF\model.safetensors `
  --fast-src path\to\Semantic-DACVAE-Japanese-32dim-Fast-Decoder\weights.pth `
  --dacvae-src path\to\Semantic-DACVAE-Japanese-32dim\weights.pth `
  --out-dir .\weights

# CPU: Build 6-TU ISA-isolated binary + final-EXE raw VEX/EVEX COMDAT & DLL audits
powershell -NoProfile -ExecutionPolicy Bypass -File cpu\src\build.ps1
```

---

## License / 授權

- Engine source code & packers: **MIT License** (see [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
- Upstream weights (`Aratako/Irodori-TTS-v5-Small`, `Aratako/Irodori-TTS-v5-Small-MF`, `Aratako/Semantic-DACVAE-Japanese-32dim`, `Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder`): **MIT License**.
