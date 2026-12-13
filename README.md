# Irodori-RDNA-HIP (`v1.0`)

> Standalone native **AMD RDNA 4 / RDNA 3 HIP** inference engine (`rdna_irodori.exe`) for **[Aratako/Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)** (48 kHz expressive Japanese TTS) + 100% native FP32 **[Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)**, zero Python runtime dependency, **`~1.80 GiB` Dedicated VRAM** under `--cpu-encoders` (AVX-512 / AVX2 ModernBERT offload), dynamic Host-RAM PEFT LoRA hot-scaling (`0 MiB` permanent LoRA VRAM), and streaming OpenAI-compatible HTTP server.
>
> **繁體中文簡介**：專為 AMD RDNA 4 / RDNA 3 GPU（Windows ROCm 10.2 HIP）打造的 **Irodori-TTS v5-Small（48 kHz 日文表現力語音合成）** 獨立原生推論引擎。免 Python 執行環境，採用無損 F16 混合精度 `.rird`＋100% FP32 `.rdac` 聲碼器容器；開啟 `--cpu-encoders` 在 RX 9070 上僅佔 **`~1.80 GiB` 獨立顯存**，並支援 Host-RAM 動態 PEFT LoRA 熱調整、`[...]`／`<whisper>` 等表現力標籤與串流 OpenAI 相容 HTTP API。

---

## Paired Links / 雙向資源連結

| Resource | Link | What's Inside |
|---|---|---|
| **Pre-Packed Weights & Portable Binary (Hugging Face)** | [`Roland2531/Irodori-TTS-v5-Small-RDNA-HIP`](https://huggingface.co/Roland2531/Irodori-TTS-v5-Small-RDNA-HIP) | Lossless mixed-precision F16 **`Irodori_v5_Small_RDNA_F16.rird`** (`2.30 GiB`) + 100% FP32 **`Semantic_DACVAE_JA_32d_F32.rdac`** (`353.6 MiB`) + `bin/rdna_irodori.exe` + self-contained Windows ROCm 10.2 portable ZIP + `SHA256SUMS.txt` |
| **Prebuilt Windows Release (GitHub Releases)** | [`Irodori-RDNA-HIP v1.0`](https://github.com/ruina37520198-a11y/Irodori-RDNA-HIP/releases/latest) | Self-contained `rdna_irodori-v1.0-win64-rocm10.2-gfx1201.zip` (6-arch fat binary `rdna_irodori.exe` + all 7 matched ROCm 10.2 DLLs + kernel libraries + AMD licenses) |
| **Source Code & Packers (GitHub)** | [`ruina37520198-a11y/Irodori-RDNA-HIP`](https://github.com/ruina37520198-a11y/Irodori-RDNA-HIP) | Full HIP/C++20 source (`src/`), `.rird`/`.rdac` packers (`pack_irodori_rdna.py`, `pack_dacvae_rdna.py`), 6-arch zero-spill `build.ps1`, and FP32 PyTorch gold verification harness |

---

## Key Architecture Highlights / 核心架構特色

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

- **Hardware-verified**: **AMD Radeon RX 9070 (`gfx1201`)** on Windows 11 x64 WDDM + ROCm 10.2.
- **Compile & Zero-Spill ISA-audited only** (not physically hardware-tested): `gfx1200` (RDNA 4) and `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103` (RDNA 3) — all 6 architectures pass `build.ps1 -AuditArchs` with **`52/52` kernels, `VGPR_Spill = 0`, `SGPR_Spill = 0`**.

---

## Verified Accuracy & Speed (RX 9070 `gfx1201`, Windows ROCm 10.2)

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

## Quickstart (Windows x64) / 快速上手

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
curl http://127.0.0.1:9890/v1/audio/speech   -H "Content-Type: application/json"   -d '{
    "model": "Irodori-TTS-v5-Small",
    "voice": "default",
    "input": "[gentle, warm]おかえりなさい。今日も一日、本当にお疲れさまでした。",
    "num_steps": 30,
    "response_format": "wav"
  }' --output reply.wav
```

> **Reference Audio Best Practice (48 kHz Bandwidth Invariant)**: Always provide a **native 44.1 kHz or 48 kHz** clean speaker reference WAV. Feeding a 24 kHz downsampled reference WAV (which has a 12 kHz brickwall cutoff) causes the 48 kHz DiT + DACVAE pipeline to reproduce the 12 kHz cutoff and expose 8–12 kHz upsampler harmonics (`300 Hz` comb); using a native 44.1/48 kHz master eliminates this completely without modifying CFG scales.

---

## Packing Weights & Building from Source / 打包權重與原始碼編譯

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
- Upstream weights (`Aratako/Irodori-TTS-v5-Small` & `Aratako/Semantic-DACVAE-Japanese-32dim`): **MIT License**.
