# Irodori-CPU v2.2 DualCodec (Pure-CPU, Zero-VRAM Portable Bundle)

獨立可攜式 **Windows x86-64 純 CPU 推論引擎**（**0 MiB GPU VRAM**、**零外部執行期 DLL 依賴**），內建單一雙解碼器容器 `Irodori_DualCodec_F32.ilfm`，支援 **24 kHz Fast-Decoder (`fast24k`)** 與 **100% FP32 48 kHz Semantic-DACVAE (`dacvae48k`)** 執行期免重載動態切換，以及 **INT8 DiT (`int8`) / BF16 (`bf16`)** 模型切換。

> 僅依賴標準 Windows 系統 DLL：`KERNEL32.dll`、`WS2_32.dll`、`Normaliz.dll`、`SHELL32.dll`。

---

## 目錄結構

- `irodori_cpu.exe` — 多指令集隔離之單一可執行檔（1,384,448 bytes）
- `weights\Irodori_DualCodec_F32.ilfm` — 雙解碼器統一權重容器（`fast24k` + `dacvae48k`，100% FP32，`388.91 MiB`）
- `weights\Irodori_v5_Small_MF_INT8_DIT.icpu` — INT8 W8A8 DiT + BF16 編碼器模型（建議預設，記憶體約 1.25 GiB）
- `weights\Irodori_v5_Small_MF_BF16.icpu` — 全 BF16 模型（最高音質，記憶體約 1.55 GiB）
- `start_api.ps1` — OpenAI 相容非阻塞 HTTP 伺服器啟動腳本
- `SHA256SUMS.txt` — 執行檔與權重 SHA-256 校驗碼

---

## 支援的 CPU 指令集層級（`--isa`）

`--isa auto` 會在啟動時自動偵測並選用最高支援層級（各 TU 嚴格編譯隔離，保證不觸發非法指令）：

| `--isa` | 指令集需求 | 說明 |
|---|---|---|
| `avx512` | AVX-512F/BW/VL/DQ/VNNI/BF16 | 最高速（AMD Zen 4/5、Intel Sapphire Rapids+） |
| `avx512_vnni` | AVX-512F/BW/VL/DQ/VNNI | 無 BF16 的 AVX-512 CPU（Intel Ice/Tiger/Rocket Lake） |
| `avx2_vnni` | AVX2 + FMA + F16C + AVX-VNNI (VEX) | Intel 12–14th Gen / AMD Zen 5 等 |
| `avx2` | AVX2 + FMA + F16C | 通用現代 x86-64 CPU |
| `scalar` | x86-64 基礎指令集 | 純標量備援相容層 |

---

## 快速啟動 HTTP API（`start_api.ps1`）

```powershell
# 預設：INT8 + fast24k（24 kHz 極速，約 57x RT / 9.96s 音訊 174 ms）
.\start_api.ps1 -RefWav "path\to\ref.wav"

# 切換為 48 kHz 原生 DACVAE 預設解碼器 + BF16 模型
.\start_api.ps1 -Model bf16 -Decoder dacvae48k -Threads 12 -Port 8099 -RefWav "path\to\ref.wav"

# 查看偵測到的 CPU 拓撲與支援指令集
.\irodori_cpu.exe --cpu-info
```

> **零 VRAM / 低記憶體按需載入**：預設使用 `fast24k` 時，透過 mmap 延遲分頁機制，未使用的 `dacvae48k` 權重頁（約 240 MiB）不會被讀入實體 RAM（RSS 約 `1.25 GiB`；`GPU VRAM = 0 MiB`）。

---

## CLI 單次合成範例

```powershell
# Fast 24 kHz (INT8 DiT)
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

回應標頭會附帶 `X-Irodori-Decoder` 與 `X-Audio-Sample-Rate`（`24000` 或 `48000`）。

---

## 參數備註 (`start_api.ps1`)

> 註：PowerShell 中 `$Host` 為唯讀內建變數，因此腳本使用 `-HostAddr` 參數（預設 `"127.0.0.1"`）對應執行檔的 `--host`。
