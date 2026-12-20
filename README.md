# Irodori-RDNA-HIP (`v1.0` GPU + `v2.3` Pure-CPU DualCodec)

> Standalone native **AMD RDNA 4 / RDNA 3 HIP** (`rdna_irodori.exe`) **and** **Universal Multi-ISA Pure-CPU** (`irodori_cpu.exe`, **0 MiB GPU VRAM**, zero external DLLs) inference engines for **[Aratako/Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)** / **[Irodori-TTS-v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF)** (4-step MeanFlow), **[Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)** (48 kHz), and **[Semantic-DACVAE-Japanese-32dim-Fast-Decoder](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder)** (24 kHz). Zero Python runtime dependency, OpenAI-compatible non-blocking HTTP API.
>
> **繁體中文簡介**：本倉庫同時收錄兩套免 Python 執行環境的 **Irodori-TTS v5-Small 日文表現力語音合成**原生推論引擎：
> 1. **GPU 版（`rdna_irodori.exe` v1.0，AMD RDNA 4 / RDNA 3 Windows ROCm 10.2 HIP）**：無損 F16 `.rird`＋100% FP32 48 kHz `.rdac`，開啟 `--cpu-encoders` 在 RX 9070 上僅佔 **`~1.80 GiB` 獨立顯存**，支援 Host-RAM 動態 PEFT LoRA 熱調整。
> 2. **純 CPU 雙解碼器版（`irodori_cpu.exe` v2.3 DualCodec，0 MiB GPU VRAM、零外部 DLL）**：支援 5 層 x86-64 ISA 嚴格隔離（`AVX512_FULL` → `SCALAR`）、4 步 MeanFlow（v2.3 零崩潰 Group-80 INT8 DiT / BF16 + FP32 SDPA Q/K + FP32 SpeakerEnc + Blackman-Harris-32 重取樣器 + 零溢位 6-Row SDPA / 全暫存器 G80 核心加速）與單一統一權重容器 `Irodori_DualCodec_F32.ilfm`，可於 CLI 與單次 HTTP 請求動態免重載切換 **`fast24k`（24 kHz，最高 `53.5× RT`）** 與 **`dacvae48k`（48 kHz 原生音質，`8.6× RT`）**。

---

## Paired Links / 雙向資源連結

| Resource | Link | What's Inside |
|---|---|---|
| **Pre-Packed Weights & Portable Binaries (Hugging Face)** | [`Roland2531/Irodori-TTS-v5-Small-RDNA-HIP`](https://huggingface.co/Roland2531/Irodori-TTS-v5-Small-RDNA-HIP) | **GPU**: `Irodori_v5_Small_RDNA_F16.rird` (`2.30 GiB`) + `Semantic_DACVAE_JA_32d_F32.rdac` (`353.6 MiB`) + `bin/rdna_irodori.exe` + ROCm 10.2 portable ZIP<br>**CPU (`cpu/`)**: `Irodori_DualCodec_F32.ilfm` (`388.9 MiB`) + `Irodori_v5_Small_MF_INT8_DIT.icpu` (`2.35 GiB`, v2.3 Group-80) + `Irodori_v5_Small_MF_BF16.icpu` (`2.49 GiB`, FP32 SpeakerEnc) + `irodori_cpu.exe` (`1.41 MiB`) + standalone ZIP |
| **Pure-CPU DualCodec Release (GitHub Releases)** | [`Irodori-CPU v2.3 DualCodec`](https://github.com/ruina37520198-a11y/Irodori-RDNA-HIP/releases/tag/cpu-v2.3-dualcodec) | Standalone `irodori_cpu-v2.3-dualcodec-win64.zip` (`609.7 KiB`, **zero external DLLs**) + `start_api.ps1` + `SHA256SUMS.txt` |
| **GPU RDNA 4/3 Release (GitHub Releases)** | [`Irodori-RDNA-HIP v1.0`](https://github.com/ruina37520198-a11y/Irodori-RDNA-HIP/releases/tag/v1.0) | Self-contained `rdna_irodori-v1.0-win64-rocm10.2-gfx1201.zip` (6-arch fat binary `rdna_irodori.exe` + all 7 matched ROCm 10.2 DLLs + kernel libraries + AMD licenses) |
| **Source Code & Packers (GitHub)** | [`ruina37520198-a11y/Irodori-RDNA-HIP`](https://github.com/ruina37520198-a11y/Irodori-RDNA-HIP) | GPU HIP/C++20 source (`src/`), Pure-CPU multi-ISA C++20 source (`cpu/src/`), packers, build scripts, and FP32 PyTorch gold verification harnesses |

---

## Pure-CPU DualCodec Engine (`cpu/`, `irodori_cpu.exe` v2.3)

See [`cpu/README.md`](cpu/README.md) for full CLI / HTTP documentation.

### Highlights & v2.3 Quality-Hardening
- **Zero-Collapse Group-80 INT8 Quantization (Eliminates 24 kHz INT8 Vocal Tremor)**:
  - Upgrades DiT MLP (`w13`, `w2` — 63.3% of DiT FLOPs, exact multiple of `G=80` with zero padding) to zero-calibration **Group-K=80 (`DTYPE_I8_G80_PACK`) W8A8**, while keeping DiT Attention (`wqkvg`, `wo`, `wk_*`, `wv_*`) in **BF16**.
  - Eliminates the v2.2 per-row W8A8 outlier collapse (`5/8` seeds `<15 dB` -> **`0/8` drops**, `25.5 dB` mean / `19.6 dB` min vs PyTorch FP32); real end-to-end 24 kHz waveform SNR vs BF16 rises by **`+6.67 dB`** (`9.91 → 16.58 dB`) and Log-STFT spectral error drops **`2.48×`**.
- **Full FP32 DiT FlashAttention Q/K + FP32 `SpeakerEnc` + Blackman-Harris-32 Resampler**:
  - DiT `sdpa_dit_zerocopy_gated` now computes Q/K in full **FP32** (lifting BF16 8-seed parity to **`32.2 dB`** vs PyTorch FP32 and accelerating AVX2/AVX512_VNNI).
  - 8-layer `SpeakerEnc` runs once per reference voice (cached in 4-slot LRU -> **`0 ms`** runtime cost) and is packed in **`DTYPE_F32_PACK`** (`30.9 dB → >110 dB` speaker timbre fidelity).
  - Upgraded `resample_sinc` from Hamming-16 to **4-term Blackman-Harris-32** with strict cutoff (`57.0 dB → 132.3 dB` stopband rejection at `44.1k→48k`).
- **Zero-Spill SIMD Kernel Acceleration (Binary-Only Update, Zero Weight Changes)**:
  - Single-pass 5-ZMM `pack_a_u8_g80`, 100% register-resident `4×48` / `4×2` (AVX-512, **0 stack spills / 0 store-pipe stalls on Zen 4 & Zen 5**) and branchless `4×16` / `4×8` (AVX2) Group-80 W8A8 microkernels, 4 KiB L1-staged contiguous single-barrier `dit_qkv_rope_packk` (-48 thread barriers/utterance), and explicit 24-ZMM zero-spill **6-row** FlashAttention (`QK 6×32` + `PV 6×64`, `Q_TASK=30`).
  - Lifts `AVX512_FULL 12T` to **`185.6 ms` (`53.5× RT`)**, `8T` to **`230.3 ms` (`43.1× RT`)**, `AVX512_VNNI 8T` to **`30.9× RT`**, and `AVX2_VNNI` to **`16.5× RT` (8T) / `21.8× RT` (12T)** with identical v2.3 zero-tremor weights.
- **Unified Dual-Codec Container (`Irodori_DualCodec_F32.ilfm`, `388.91 MiB`, 100% FP32)**:
  - Packs the shared 48 kHz Semantic-DACVAE reference encoder, the **24 kHz LFM Fast-Decoder (`fast24k`, 9.2M)**, and the **48 kHz Semantic-DACVAE decoder (`dacvae48k`, 84M)** into one 64-byte aligned mmap container (`flags=7`, unchanged from v2.2!).
  - **Zero-Fault Demand Paging**: When serving `fast24k`, the ~240 MiB 48 kHz DACVAE weight pages remain untouched on disk (`~1.23–1.52 GiB` RSS, `0 MiB` GPU VRAM).
  - **Dynamic Switching Without Restart**: Choose `--decoder auto|fast24k|dacvae48k` on CLI/startup, or pass `"decoder": "fast24k"` / `"decoder": "dacvae48k"` per request to `POST /v1/audio/speech` (returns `X-Irodori-Decoder` & `X-Audio-Sample-Rate` headers; invalid names return HTTP `400`).
- **5-Tier Strict ISA-Isolated Multi-TU Build (Zero External DLLs)**:
  - Compiled into 6 separate translation units audited via `llvm-objdump` to guarantee **zero** illegal instructions on older x86-64 CPUs: `AVX512_FULL` → `AVX512_VNNI` → `AVX2_VNNI` (32 VEX `vpdpbusd`, 0 EVEX) → `AVX2_FMA` → `SCALAR`.
  - Links **only** standard Windows system DLLs (`KERNEL32.dll`, `WS2_32.dll`, `Normaliz.dll`, `SHELL32.dll`).
  - Full UTF-8 Windows paths (Chinese/Japanese), 8/16/24/32 PCM & 32f/64f WAV reference loader, physical/P-core auto-threading (`--threads 0`), and 8-slot style/voice + 4-slot speaker LRU caches.

### Verified Pure-CPU Parity & Performance (AMD Ryzen 7 9800X3D, Windows 11 x64, 0 MiB VRAM)

| Mode (`12 threads`, `9.92 s` warm `01_daily`) | Total Time (RT Speedup) | Decoder Time | Short (`2.60 s`) | Physical RAM (RSS) |
|---|---:|---:|---:|---:|
| **v2.3 INT8 (G=80) + `fast24k` (`AVX512_FULL`)** | **`185.6 ms` (`53.5× RT`)** | `14.2 ms` | **`71.3 ms`** | **`1516.8 MiB`** |
| **v2.3 BF16 + `fast24k` (`AVX512_FULL`)** | **`227.1–235.3 ms` (`42.2–43.7× RT`)** | `14.9 ms` | **`86.1 ms`** | `1663.4 MiB` |
| **v2.3 INT8 (G=80) + `fast24k` (`AVX2_VNNI`)** | **`455.8 ms` (`21.8× RT`)** | `22.9 ms` | **`159.0 ms`** | `1516.8 MiB` |
| **v2.3 INT8 (G=80) + `dacvae48k` (`AVX512_FULL`)** | **`1156.2 ms` (`8.6× RT`)** | `983.4 ms` | **`297.8 ms`** | `1731.8 MiB` |
| **v2.3 BF16 + `dacvae48k` (`AVX512_FULL`)** | **`1178.9 ms` (`8.4× RT`)** | `966.0 ms` | **`319.2 ms`** | `1877.9 MiB` |
| **v2.3 INT8 (G=80) + `dacvae48k` (`AVX2_FMA`)** | `2188.8 ms` (`4.5× RT`) | `1577.6 ms` | `553.8 ms` | `1725.4 MiB` |
| Reference: PyTorch CPU FP32 (48 kHz decode only, no watermark) | — | `2148.4 ms` | — | — |

> With default `--threads 0` (8 physical cores): `v2.3 INT8 + fast24k` runs at **`43.1× RT` (`230.3 ms`)** on `AVX512_FULL`, **`30.9× RT` (`321.0 ms`)** on `AVX512_VNNI`, **`16.5× RT` (`601.3 ms`)** on `AVX2_VNNI`, and **`11.9× RT` (`831.5 ms`)** on `AVX2_FMA`.

- **PyTorch FP32 Gold Parity (`--verify-gold`, `9.92 s`, ALL 5 ISA tiers `EXIT=0`)**:
  - `LFM Fast-Decoder (24 kHz)`: **`113.88 dB`** (`AVX512_FULL`) / **`113.80 dB`** (`AVX2_FMA`), `max_abs = 0.000005`, `cos = 1.0000000`.
  - `Semantic-DACVAE (48 kHz)`: **`117.03 dB`** (`AVX512_FULL` & `AVX2_FMA`), `max_abs = 0.000003`, `cos = 1.0000000` (2.18× faster than PyTorch CPU FP32 at 12T).
  - `v2.3 INT8_DIT` (`G=80` MLP + `BF16` Attn): `0/16` seeds collapsing `<18 dB` (`mean 25.67 dB`, `min 18.33 dB` vs PyTorch FP32 across 16-seed stress test; `21.55 dB` `AVX512_FULL` / `22.95 dB` `AVX512_VNNI` on `--verify-gold`).

### Pure-CPU Quickstart (Windows x64)

1. Extract `irodori_cpu-v2.3-dualcodec-win64.zip` from Releases.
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

### Packing CPU Weights & Building from Source

```powershell
# Pack 4-step MeanFlow (.icpu) + DualCodec 24k/48k (.ilfm)
python cpu\src\pack_irodori_cpu.py `
  --mf-src path\to\Irodori-TTS-v5-Small-MF\model.safetensors `
  --fast-src path\to\Semantic-DACVAE-Japanese-32dim-Fast-Decoder\weights.pth `
  --dacvae-src path\to\Semantic-DACVAE-Japanese-32dim\weights.pth `
  --out-dir .\weights

# Build 6-TU ISA-isolated binary + automated objdump ISA & DLL audits (LLVM clang++ + VS C++ Build Tools)
powershell -NoProfile -ExecutionPolicy Bypass -File cpu\src\build.ps1
```

---

## GPU Engine: Key Architecture Highlights (`src/`, `rdna_irodori.exe` v1.0)

- **Lossless Mixed-Precision `.rird` + Sacred 100% FP32 `.rdac` Vocoder**:
  - `Irodori_v5_Small_RDNA_F16.rird` embeds the binary Unigram tokenizer (`102,414` vocab incl. all 14 verbatim scoped tags: `<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>`, `<forceful>` and closers), converts only large 2D Transformer matrices (`rows*cols >= 4096`) to FP16, and keeps all 1D norms/biases, conditioning MLPs, AdaLN projections, projectors, and `duration_predictor` heads in native **FP32**.
  - `Semantic_DACVAE_JA_32d_F32.rdac` folds WeightNorm and Snake1d `inv_alpha` in FP64→FP32, strips dead watermark branches, and runs **100% FP32** channel-last `Conv1d` / zero-atomic `ConvTranspose1d` with overlap-discard streaming (`FIRST_CHUNK_LAT = 18` = `0.72 s` first chunk, `CHUNK_LAT = 36`, `PAD = 10 > 7.14` receptive field).
- **Wave-2 Ultra-Low VRAM (`~1.80 GiB` Dedicated VRAM on RX 9070)**:
  - **`--cpu-encoders`**: Runs both ModernBERT-ja-310M text/caption encoders in Host RAM via runtime-dispatched AVX-512 / AVX2 (`--cpu-threads`, default `min(6, hw_cores)`), skips unused `prefix_encoder`, and shares one unified `152 MiB` GPU workspace (`BASE_WS_FLOATS = 38M`) across DiT, DACVAE, and startup reference encoders (~`1.54 GiB` VRAM saved).
  - **Dynamic Host-RAM PEFT LoRA (`--lora-adapter <dir> --lora-scale <float>`)**: Loads standard PEFT `adapter_config.json` + `adapter_model.safetensors` directly with **`0 MiB` permanent LoRA VRAM** (strip-tiled `2×4 MiB` GPU staging) and per-request hot `lora_scale` updates without restart.
- **Turbo RF-DiT & Non-Blocking HTTP Server**:
  - 4-warp (`64 Q/CTA`) RDNA 4/3 FP16 WMMA FlashAttention-2 with fused Sigmoid gate, uniform `__ballot` 32-key CFG mask-skipping, and 8-slot GPU LRU `style_caption` cache.
  - Non-blocking `GET /healthz`, `GET /v1/models`, and streaming `POST /v1/audio/speech` (`response_format`: `"wav"` 48 kHz PCM16 or `"pcm"` raw 48 kHz s16le; supports `input`, `voice`, `instructions`/`style_caption`, `voice_caption`, `speed`/`duration_scale`, `num_steps`, `seed`, `cfg_scale_*`, `lora_scale`, `trim_tail`).
  - Auto-selects the highest-tier discrete RDNA GPU when `HIP_VISIBLE_DEVICES` is unset and uses `hipDeviceScheduleBlockingSync` to avoid Windows WDDM 1-core spin-wait.

---

## Hardware Verification Scope / 硬體實測範圍

- **GPU Engine (`rdna_irodori.exe`)**:
  - **Hardware-verified**: **AMD Radeon RX 9070 (`gfx1201`)** on Windows 11 x64 WDDM + ROCm 10.2.
  - **Compile & Zero-Spill ISA-audited only** (not physically hardware-tested): `gfx1200` (RDNA 4) and `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103` (RDNA 3) — all 6 architectures pass `build.ps1 -AuditArchs` with **`52/52` kernels, `VGPR_Spill = 0`, `SGPR_Spill = 0`**.
- **Pure-CPU Engine (`irodori_cpu.exe`)**:
  - **Hardware-verified**: **AMD Ryzen 7 9800X3D** on Windows 11 x64 across all 5 runtime ISA tiers (`AVX512_FULL`, `AVX512_VNNI`, `AVX2_VNNI`, `AVX2_FMA`, `SCALAR`) via `--isa` override + automated `llvm-objdump` per-TU instruction isolation audit.

---

## Verified GPU Accuracy & Speed (RX 9070 `gfx1201`, Windows ROCm 10.2)

### Module-by-Module Parity vs PyTorch FP32 (`--verify-gold`, `11/11` PASS)

| Module | Measured SNR vs PyTorch FP32 |
|---|---:|
| Semantic-DACVAE Encode | **`98.77 dB`** |
| ModernBERT-ja-310M Text Encoder | **`71.36 dB`** |
| RF-DiT Step-0 Velocity | **`65.14 dB`** |
| RF-DiT 40-Step Full CFG Latent | **`47.65 dB`** |
| Semantic-DACVAE 48 kHz Decode | **`114.24 dB`** |
| Warm E2E Speed (`13.84 s` 48 kHz audio, 40 steps) | **`655.7 ms` (`RTF = 0.047`, `~21×` real-time)** |
| Dedicated VRAM (`--cpu-encoders`) | **`~1.80 GiB`** |

---

## GPU Quickstart (Windows x64) / GPU 版快速上手

1. Extract `rdna_irodori-v1.0-win64-rocm10.2-gfx1201.zip` (zero external ROCm SDK installation required).
2. Download `Irodori_v5_Small_RDNA_F16.rird` and `Semantic_DACVAE_JA_32d_F32.rdac` from [`Roland2531/Irodori-TTS-v5-Small-RDNA-HIP`](https://huggingface.co/Roland2531/Irodori-TTS-v5-Small-RDNA-HIP).
3. Run CLI synthesis or launch the OpenAI-compatible HTTP server:

```powershell
# CLI synthesis (with a clean 48 kHz speaker reference WAV)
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

---

## Packing GPU Weights & Building from Source

```powershell
# Pack upstream Aratako/Irodori-TTS-v5-Small into .rird (lossless F16 mixed-precision)
python src\pack_irodori_rdna.py `
  --model-dir path\to\Irodori-TTS-v5-Small `
  --output Irodori_v5_Small_RDNA_F16.rird `
  --mode f16

# Pack upstream Aratako/Semantic-DACVAE-Japanese-32dim into 100% FP32 .rdac
python src\pack_dacvae_rdna.py `
  --weights path\to\Semantic-DACVAE-Japanese-32dim\weights.pth `
  --output Semantic_DACVAE_JA_32d_F32.rdac

# Build 6-arch fat binary + zero-spill ISA audit (requires ROCm 10.2 LLVM 24 SDK)
powershell -NoProfile -ExecutionPolicy Bypass -File src\build.ps1 -RocmRoot "C:\Path\To\ROCm10.2\_rocm_sdk_devel" -AuditArchs
```

---

## License / 授權

- Engine source code & packers: **MIT License** (see [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
- Upstream weights (`Aratako/Irodori-TTS-v5-Small`, `Aratako/Irodori-TTS-v5-Small-MF`, `Aratako/Semantic-DACVAE-Japanese-32dim`, `Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder`): **MIT License**.
