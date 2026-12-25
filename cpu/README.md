# Irodori-CPU v2.3.1 DualCodec (Hardened Pure-CPU, Zero-VRAM Portable Bundle)

獨立可攜式 **Windows x86-64 純 CPU 推論引擎**（**0 MiB GPU VRAM**、**零外部執行期 DLL 依賴**），內建單一雙解碼器容器 `Irodori_DualCodec_F32.ilfm`，支援 **24 kHz Fast-Decoder (`fast24k`)** 與 **100% FP32 48 kHz Semantic-DACVAE (`dacvae48k`)** 執行期免重載動態切換，以及 **v2.3 零崩潰分組 INT8 DiT (`int8`) / BF16 (`bf16`)** 模型切換。

> 僅依賴標準 Windows 系統 DLL：`KERNEL32.dll`、`WS2_32.dll`、`Normaliz.dll`、`SHELL32.dll`。  
> **v2.3.1 為純執行檔升級**：既有 v2.3 的 `.icpu` 與 `.ilfm` 權重容器 **100% 位元相容、免重新下載**！

---

## v2.3.1 安全加固與核心效能升級（相較 v2.3）

1. **HTTP 介面與執行期安全加固**：
   - `POST /v1/audio/speech` 強制執行 `--voice` 預設白名單檢查（防止透過 `voice` 欄位任意讀取檔案系統路徑），並對 `style_caption` / `voice_caption` 施加位元組與 token 上限。
   - 嚴格隔離背景 worker 例外處理，確保異常請求只回傳標準錯誤碼而不影響伺服器常駐穩定性。
2. **POSIX `mmap()` 4096B 頁對齊與容器邊界校驗**：
   - `MmapFile` 強化 POSIX `mmap()` 4096 位元組對齊與常規檔案檢查，並在載入期對 `.icpu`、`.ilfm` 及 WAV 參考音訊執行完整 header 邊界、張量形狀與 dtype 校驗。
3. **`AdaLN` 199.2 MiB 預計算快取與 AVX-512 `w13 6×(16+16)` 零溢位核心**：
   - 新增可複用 `AdaLN` 預計算表快取，避免推論步進重複計算 AdaLN MLP。
   - 升級 AVX-512 DiT MLP `w13` SwiGLU 微核心為全暫存器 **`6×(16+16)` 零溢位分塊**（27 ZMM、降低 33.3% L2→L1D 權重頻寬），並搭配 **融合 `AdaLN + pack_a`** 與 **向量化 RoPE** 減少額外記憶體來回與執行緒屏障。
4. **ModernBERT 並行／融合加速與 DualCodec 尾部預截斷**：
   - ModernBERT 編碼器改為並行與融合管線（融合 QKV 分割 + SIMD split-half RoPE + K-tile 打包），減少中間暫存與同步開銷。
   - DualCodec 支援依模型感受野安全預截斷尾部影格（**`RF_PAD = 36` (`fast24k`) / `RF_PAD = 10` (`dacvae48k`)**），先截斷再解碼避免無效尾段算力浪費，並對 `48k→24k` 輸出加入峰值限制器（limiter）。
5. **連結後最終 EXE 原始 VEX/EVEX COMDAT 稽核**：
   - `build.ps1` 除單一 TU 靜態隔離檢查外，新增針對最終連結產物 `irodori_cpu.exe` 與連結器 `.map` 的原始 VEX (`c4`/`c5`)／EVEX (`62`) 前綴位元組 COMDAT 稽核，以及 AVX-512 核心零 ZMM 堆疊溢位回歸閘門。

---

## v2.3 音質與架構基礎（完整保留）

1. **零崩潰 Group-K=80 INT8 量化（徹底消除 24 kHz INT8 偶發抖動）**：
   - DiT MLP (`w13` / `w2`) 採用免校準 **Group-K=80 (`DTYPE_I8_G80_PACK`) W8A8**，DiT Attention (`wqkvg` / `wo` / `wk_*` / `wv_*`) 保持 **BF16**。
   - 解決舊版逐列全層 INT8 在 SwiGLU 極值與 Attention Softmax 下 5/8 種子跌破 15 dB 的問題；8 種子實機波形與 BF16 的平均 SNR 提升 **`+6.67 dB`**（`9.91 → 16.58 dB`）、Log-STFT 頻譜誤差降為 **`1/2.48`**（`0/8` 崩潰）。
2. **DiT FlashAttention 全 FP32 Q/K + 零溢位 6-Row SDPA**：消除 BF16 Q/K 捨入漂移（BF16 8 種子 vs PyTorch FP32 達 `32.2 dB`），並以顯式 24-ZMM 零溢位 6-Row 核心（`QK 6×32` + `PV 6×64`）兼顧速度與精度。
3. **`SpeakerEnc` 原生 FP32 (`DTYPE_F32_PACK`)**：每個參考音色啟動時僅算一次並進 4 槽 LRU 快取（推論期 **`0 ms`** 額外開銷），說話人特徵保真度 **`>110 dB`**。
4. **4-Term Blackman-Harris-32 Sinc 重取樣器**：重取樣止帶抑制度達 **`132.3 dB`**（`44.1k→48k`）。

---

## 目錄結構

- `irodori_cpu.exe` — 5 層指令集嚴格隔離之單一可執行檔（`1,614,848` bytes / `1.54 MiB`）
- `weights\Irodori_DualCodec_F32.ilfm` — 雙解碼器統一權重容器（`fast24k` + `dacvae48k`，100% FP32，`388.91 MiB`，與 v2.2/v2.3 位元完全相容免重載）
- `weights\Irodori_v5_Small_MF_INT8_DIT.icpu` — v2.3 零崩潰分組 INT8 (MLP G=80) + BF16 Attn + FP32 SpeakerEnc（建議預設，`2.35 GiB`，與 v2.3 位元完全相容免重載）
- `weights\Irodori_v5_Small_MF_BF16.icpu` — 全 BF16 + FP32 SpeakerEnc 模型（最高保真度，`2.49 GiB`，與 v2.3 位元完全相容免重載）
- `start_api.ps1` — OpenAI 相容非阻塞 HTTP 伺服器啟動腳本
- `SHA256SUMS.txt` — 執行檔與權重 SHA-256 校驗碼

---

## 支援的 CPU 指令集層級（`--isa`）

`--isa auto` 會在啟動時自動偵測並選用最高支援層級（各 TU 嚴格編譯隔離 + 最終 EXE COMDAT VEX/EVEX 稽核，保證不觸發非法指令）：

| `--isa` | 指令集需求 | 說明 |
|---|---|---|
| `avx512` | AVX-512F/BW/VL/DQ/VNNI/BF16 | 最高速（AMD Zen 4/5、Intel Sapphire Rapids+） |
| `avx512_vnni` | AVX-512F/BW/VL/DQ/VNNI | 無 BF16 的 AVX-512 CPU（Intel Ice/Tiger/Rocket Lake） |
| `avx2_vnni` | AVX2 + FMA + F16C + AVX-VNNI (VEX) | Intel 12–14th Gen / Core Ultra / AMD Zen 5 等（VEX `vpdpbusd`，0 EVEX） |
| `avx2` | AVX2 + FMA + F16C | 通用現代 x86-64 CPU |
| `scalar` | x86-64 基礎指令集 | 純標量備援相容層 |

---

## 快速啟動 HTTP API（`start_api.ps1`）

```powershell
# 預設：v2.3 INT8 + fast24k（24 kHz 極速）
.\start_api.ps1 -RefWav "path\to\ref.wav"

# 切換為 48 kHz 原生 DACVAE 預設解碼器 + BF16 模型
.\start_api.ps1 -Model bf16 -Decoder dacvae48k -Threads 12 -Port 8099 -RefWav "path\to\ref.wav"

# 查看偵測到的 CPU 拓撲與支援指令集
.\irodori_cpu.exe --cpu-info
```

> **零 VRAM / 低記憶體按需載入**：預設使用 `fast24k` 時，透過 mmap 延遲分頁機制，未使用的 `dacvae48k` 權重頁（約 240 MiB）不會被讀入實體 RAM（`GPU VRAM = 0 MiB`）。

---

## CLI 單次合成範例

```powershell
# Fast 24 kHz (Group-80 INT8 DiT)
.\irodori_cpu.exe `
  --model .\weights\Irodori_v5_Small_MF_INT8_DIT.icpu `
  --codec .\weights\Irodori_DualCodec_F32.ilfm `
  --decoder fast24k `
  --ref-wav "path\to\ref.wav" `
  --text "おはよう、指揮官。" `
  --out out_24k.wav

# 原生 48 kHz Semantic-DACVAE (BF16)
.\irodori_cpu.exe `
  --model .\weights\Irodori_v5_Small_MF_BF16.icpu `
  --codec .\weights\Irodori_DualCodec_F32.ilfm `
  --decoder dacvae48k `
  --ref-wav "path\to\ref.wav" `
  --text "おはよう、指揮官。" `
  --out out_48k.wav
```

---

## HTTP 動態切換解碼器（免重啟）

伺服器啟動後可對同一個 `http://127.0.0.1:8099` 端點於每個請求指定 `"decoder": "fast24k"` 或 `"decoder": "dacvae48k"`：

```powershell
# 查詢健康狀態與可用解碼器
Invoke-RestMethod http://127.0.0.1:8099/healthz

# 請求 24 kHz Fast-Decoder
Invoke-WebRequest -Method Post -Uri http://127.0.0.1:8099/v1/audio/speech `
  -ContentType "application/json; charset=utf-8" `
  -Body '{"input":"指揮官、おかえりなさい！","decoder":"fast24k","seed":42}' `
  -OutFile req_24k.wav

# 同伺服器即時切換 48 kHz Semantic-DACVAE
Invoke-WebRequest -Method Post -Uri http://127.0.0.1:8099/v1/audio/speech `
  -ContentType "application/json; charset=utf-8" `
  -Body '{"input":"指揮官、おかえりなさい！","decoder":"dacvae48k","seed":42}' `
  -OutFile req_48k.wav
```

回應標頭會附帶 `X-Irodori-Decoder` 與 `X-Audio-Sample-Rate`（`24000` 或 `48000`）；傳入未知解碼器或未登記於 `--voice` 白名單的音色名稱將回傳 HTTP `400 Bad Request`。

---

## 參數備註 (`start_api.ps1`)

> 註：PowerShell 中 `$Host` 為唯讀內建變數，因此腳本使用 `-HostAddr` 參數（預設 `"127.0.0.1"`）對應執行檔的 `--host`。
