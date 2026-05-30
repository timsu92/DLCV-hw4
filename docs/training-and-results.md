# PromptIR 雨/雪還原：訓練過程、推論方式與結果報告

> 單一 PromptIR 模型同時還原雨、雪退化影像。記錄至 2026-05-31 為止的訓練配置、
> 工程問題與修復、推論方式、PSNR 結果，以及對 33 dB 目標差距的診斷與後續計畫。

---

## 1. 資料與切分

| 項目 | 值 |
|------|-----|
| 訓練配對 | rain 1520 + snow 1520 = 3040（完全平衡） |
| 驗證配對 | rain 80 + snow 80 = 160（場景級切分，`val_ratio=0.05`） |
| 影像尺寸 | 256×256 |
| 切分方式 | **場景級**（`scene_level_split`）：同一乾淨場景的多個雨變體不跨 train/val，避免洩漏 |

**關鍵退化特性（決定後續所有設計）：**

| 天氣 | 退化輸入 PSNR | 平均殘差 `\|degraded−clean\|` L1 |
|------|--------------|-------------------------------|
| rain | 12.40 dB（極重） | **0.2047** |
| snow | 22.30 dB（較輕） | **0.0448** |

> 雨的殘差是雪的 **4.57 倍**。樣本數雖平衡，但每張雪對 loss 的天然貢獻小 4.5 倍——
> 這是後文「雨修得好、雪修得差」的結構性根因。

退化模型經校正為 **光度 + 加性層**：`degraded = a·clean + b + 退化層`
（rain `a=0.845, b=73`；snow `a=0.891, b=26`，0–255 域；存於 `degradation_stats.json`）。

---

## 2. 訓練管線

### 2.1 三階段漸進解析度（progressive resolution）

每個 stage 繼承前一 stage 權重，逐步放大 patch 並降低 LR：

| stage | patch | epochs | batch×accum（÷2卡） | 等效 batch | LR | loss |
|-------|-------|--------|--------------------|-----------|-----|------|
| 0 | 128 | 100 | 4×2 | 16 | 2e-4 | 全項 |
| 1 | 192 | 50 | 2×4 | 16 | 1e-4 | 全項 |
| 2 | 256 | 100 | 1×8 | 16 | 5e-5 | 純 Charbonnier |

- **warmup→cosine**：每 stage 前 500 iter 線性 warmup，之後 cosine 衰減到 `min_lr=1e-6`。
- **EMA**：`decay=0.999`，驗證與存檔皆用 EMA 權重（shadow model）。
- **兩階段 loss**：stage 0/1 用全項損失學結構/高頻；stage 2 切純 Charbonnier 衝像素 PSNR。

### 2.2 損失函數（`CombinedLoss`）

| 項 | 權重 | 作用 | 使用階段 |
|----|------|------|---------|
| Charbonnier | 1.0 | 主像素損失 | 全部 |
| FFT | 0.02 | 高頻/雨霧頻譜 | stage 1 |
| Edge (Sobel) | 0.03 | 邊緣結構 | stage 1 |
| MS-SSIM | 0.05 | 多尺度結構（小圖自適應退回 SSIM） | stage 1 |
| CE (cls) | 0.05 | prompt 雨/雪分類輔助監督 | stage 1 |
| Deg-map L1 | 0.05 | 退化圖空間定位（合成樣本權重 1.0，真實 0.5） | stage 1 |

### 2.3 資料合成與增強

- **`p_synth=0.5`**：每張訓練樣本有 50% 機率用線上合成退化取代真實配對。
- **`cross_weather=true`**：合成時 50% 機率把天氣翻面（雨場景套雪、反之），逼單一模型學雙天氣。
- **合成天氣比例**：基礎 50/50 + 翻面 → 合成樣本天氣仍 50/50（但同樣帶 4.5× 強度失衡）。
- **合成資料在 stage 0/1/2 全部使用；驗證永遠 `p_synth=0`（只用真實配對）。**
- 幾何增強僅水平/垂直翻轉，**不做 90° 旋轉**（保留雨條方向先驗：離垂直 ≤15°）。

### 2.4 分散式訓練（DDP）

- `torchrun --nproc_per_node=2`，NCCL all-reduce，每卡一進程。
- 早期試過 `DataParallel` 實測**慢 9 倍**（2.1 vs 18.9 img/s），改用 DDP。
- 每卡 batch 依 VRAM 實測決定（12GB/卡，GPU1 另有程序佔 2.4GB）。
- `--resume` / `--start-stage` / `--run-dir`：支援從某 stage 的 checkpoint 接續，
  沿用同一 run dir 並續寫 `history.json`（保留完整三階段 loss 曲線供報告）。

---

## 3. 工程問題與修復（除錯紀錄）

| # | 問題 | 根因 | 修復 |
|---|------|------|------|
| 1 | cuFFT 在 192px、AMP 下崩潰 | cuFFT 半精度只支援 2 的次方尺寸（192/8=24 非次方） | `FrequencyBlock` 強制 fp32 FFT（autocast 關閉 + `.float()`） |
| 2 | DataParallel 慢 9 倍 | GIL/單進程複製開銷 | 改用 DDP（多進程） |
| 3 | 梯度累積尾端丟梯度 | `len(loader)` 非 `accum_steps` 整數倍時最後一組沒 flush | epoch 結尾補 flush |
| 4 | `_crop` 對 (H,W,1) mask 崩潰 | patch≥影像時 `PIL.fromarray` 對單通道失敗 | `<=`→`<`、相等不 resize、resize 對單通道安全 |
| 5 | **stage 2 第 2 個 iteration DDP 崩潰** | stage 2 切純 Charbonnier，cls 輔助頭（參數 555/556）不進 loss → DDP reducer 等不到該梯度（`Expected to have finished reduction...`） | DDP 加 `find_unused_parameters=True`：註冊 backward 結束 callback 強制標記未用參數為 ready |

> 問題 5 是本輪訓練的主要中斷點。stage 0/1 因用全項 loss（含 cls）所以沒事，
> 一切到 stage 2 才暴露。修復後從 `stage1.ckpt` 接續，未浪費前 5.5h 成果。

---

## 4. 推論方式（`predict_npz`）

- 載入 `best.ckpt`（EMA 權重）。
- **TTA**：水平/垂直翻轉的多視圖平均（`infer.tta=true`）。
- 全圖一次前向（256×256 不需切塊）。
- 取模型輸出字典的 `"out"`（其餘 `cls_logits`/`deg_map`/`photo_ab` 為輔助頭，推論不用）。
- 輸出 `pred.npz`：dict 以檔名為 key，值為 `(3,H,W)` uint8，共 100 張。

---

## 5. 結果

### 5.1 各階段 val PSNR（EMA，256px 真實配對）

| stage | patch | epochs | val PSNR | loss 收斂 |
|-------|-------|--------|----------|----------|
| 0 | 128 | 100 | 22.034 | ✅ last10 平坦 |
| 1 | 192 | 50 | 23.003 | ✅ delta≈−0.01 |
| 2（首次，30ep）| 256 | 30 | 24.653 | ⚠️ 未收斂（delta=−0.001） |
| **2（重訓，100ep）** | 256 | 100 | **25.493** | ✅ delta=−0.00003 |

> 觀察：22→23 的增益主要來自解析度（128→192），非 epoch 不足。
> stage 2 從 30→100 epoch 再 +0.84 dB 後完全收斂，loss 平台期確立。

### 5.2 逐天氣分解（重訓 best.ckpt，全圖 PSNR）

| 天氣 | 退化輸入 | 模型輸出 | 增益 | 距 33 dB |
|------|---------|---------|------|---------|
| rain | 12.40 dB | 24.26 dB | **+11.85 dB** | −8.74 dB |
| snow | 22.30 dB | 26.73 dB | +4.42 dB | −6.27 dB |

各天氣 best/median/worst 樣例（`results/val_preview/`）：

| 天氣 | worst | median | best |
|------|-------|--------|------|
| rain | 18.1 dB | 23.8 dB | 29.5 dB |
| snow | 19.0 dB | 26.1 dB | 36.6 dB |

### 5.3 視覺觀察（人工檢視樣例）

- **rain_worst (18.1)**：雨大致清除，但**整張對比/飽和度被明顯放大**（非殘留雨）。
- **snow_worst/median**：小雪點多已清除，但**大雪點殘留**；還原飽和度略降。
- **snow_best (36.6)**：高 PSNR 但**整張仍滿是雪**——模型對雪近乎直通，靠「雪本就接近乾淨」騙分。
- **rain_best/median**：細節紋理還原與原圖略有差異，屬小問題。

---

## 6. 差距診斷（best=25.5 dB，距 33.01 還差 7.5 dB）

| 觀察 | 根因 | 證據 |
|------|------|------|
| rain_worst 對比/飽和度失控 | **光度頭無監督**：`(x−b)/a`，a 可低至 0.4（對比 ×2.5）；`photo_ab` 無任何 loss 約束 | `photometric.py`；loss 無 photo 項 |
| 大雪點清不掉 | **合成雪花太小**：`flake.radius=[1,2]`（直徑 3–5px），模型沒見過大雪花 | `degradation_stats.json` |
| 雪整體弱（+4.42 vs rain +11.85） | **loss 被雨主宰**：雨殘差 4.57× 大，梯度偏向修雨，模型「放棄雪」 | §1 殘差表；snow_best 直通現象 |
| 整體 7.5 dB 系統差距 | **`p_synth=0.5` 合成/真實分布不符**：半數算力學可能失真的合成資料 | train loss 漂亮但真實 val 落後 |

---

## 7. 後續計畫（規劃中的下一輪重訓）

待施作的修改（A–D 打包進一次完整重訓 stages 0–2）：

- **A. 雪花放大**：`radius [1,2]→[1,6]`，採雙峰（多數小、少數大），讓模型見過大雪花。
- **B. loss 強度再平衡**：雪權重綁殘差比（≈4.5×）或每樣本相對 loss，抵銷雨主宰。
  （注意：樣本數已 1520:1520 平衡，**按數量加權無效**，必須按強度。）
- **C. 光度頭加監督 + 收窄**：用校正參數錨定 `photo_ab→(a_deg, b_deg/255)`，
  範圍收到 a∈[0.7,1.3]、b∈[0,0.4]。
- **D. `p_synth 0.5→0.3`**：更倚賴真實配對。

> 架構級大改（更大感受野除大雪花、加大 `dim`）為更昂貴的備案，先驗證 A–D。

---

## 附錄：關鍵檔案

- 訓練進入點：`src/dlcv_hw4/scripts/train.py`（DDP + resume）
- 模型：`src/dlcv_hw4/models/promptir.py`、`photometric.py`、`frequency.py`、`prompt.py`、`degmap.py`
- 損失：`src/dlcv_hw4/losses/losses.py`
- 資料/合成：`src/dlcv_hw4/data/{dataset,synth,calibrate,split}.py`
- 推論：`src/dlcv_hw4/scripts/predict_npz.py`
- run 產物：`results/20260530-013717/`（`stage{0,1,2}.ckpt`、`best.ckpt`、`history.json`、`config.yaml`）
- 消融追蹤：`docs/ablation.md`
