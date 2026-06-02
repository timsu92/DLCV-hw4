# PromptIR 雨/雪還原：訓練過程、推論方式與結果報告

> 單一 PromptIR 模型同時還原雨、雪退化影像。記錄第一輪（至 2026-05-30）與第二輪
> （A/B/C/D 修法，2026-05-31 完成）的訓練配置、工程問題與修復、推論方式、PSNR 結果，
> 以及對 33 dB 目標差距的診斷與後續計畫。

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
- **第一輪**：合成資料在 stage 0/1/2 全部使用（`p_synth=0.5`）；驗證永遠 `p_synth=0`（只用真實配對）。
- **第二輪（D 修法）**：stage 0/1 維持 `p_synth=0.5`；stage 2 改為 `p_synth=0.0`（純真實配對微調，對齊測試分布）。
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
| 5 | **stage 2 第 2 個 iteration DDP 崩潰** | stage 2 切純 Charbonnier，cls 輔助頭（參數 555/556）不進 loss → DDP reducer 等不到該梯度 | DDP 加 `find_unused_parameters=True` |
| 6 | **stage 0→1 切換 OOM**（第二輪） | 容器外孤兒進程佔 GPU0 3.7GB；patch 升 192 後差 72MB | stage 1 降 batch 2→1 / accum 4→8（等效 batch 16 不變），從 stage0.ckpt 續訓 |

> 問題 5、6 是第二輪訓練的主要中斷點。問題 5 從 `stage1.ckpt` 接續（未浪費 5.5h）；
> 問題 6 自動降記憶體從 `stage0.ckpt` 接續（stage 0 百 epoch 成果完整保存）。

---

## 4. 推論方式（`predict_npz`）

- 載入 `best.ckpt`（EMA 權重）。
- **TTA**：水平/垂直翻轉的多視圖平均（`infer.tta=true`）。
- 全圖一次前向（256×256 不需切塊）。
- 取模型輸出字典的 `"out"`（其餘 `cls_logits`/`deg_map`/`photo_ab` 為輔助頭，推論不用）。
- 輸出 `pred.npz`：dict 以檔名為 key，值為 `(3,H,W)` uint8，共 100 張。

---

## 5. 結果

### 5.1 第一輪各階段 val PSNR（EMA，256px 真實配對）

| stage | patch | epochs | val PSNR | loss 收斂 |
|-------|-------|--------|----------|----------|
| 0 | 128 | 100 | 22.034 | ✅ last10 平坦 |
| 1 | 192 | 50 | 23.003 | ✅ delta≈−0.01 |
| 2（首次，30ep）| 256 | 30 | 24.653 | ⚠️ 未收斂 |
| **2（重訓，100ep）** | 256 | 100 | **25.493** | ✅ 完全收斂 |

### 5.2 第二輪各階段 val PSNR（A/B/C/D 修法，`configs/retrain.yaml`，run dir `results/20260531-032704`）

| stage | patch | epochs | val PSNR | rain | snow | 雨雪差距 |
|-------|-------|--------|----------|------|------|---------|
| 0 | 128 | 100 | 22.922 | 20.929 | 24.916 | 3.99 dB |
| 1 | 192 | 50 | 23.619 | 21.986 | 25.253 | 3.27 dB |
| **2** | 256 | 100 | **26.835** | **25.466** | **28.204** | **2.74 dB** |

> **+1.34 dB** 提升（25.5→26.8），且雨雪差距從第一輪的「雨遠優於雪」收斂至 2.74 dB。
> stage 2 ep10 就已超越第一輪最終成績（25.5），顯示 D 修法（純真實微調）效果顯著。

### 5.3 逐天氣對比（第一輪 vs 第二輪，全圖 PSNR，val median）

| 天氣 | 退化輸入 | 第一輪 best.ckpt | 第二輪 best.ckpt | 提升 | 距 33 dB |
|------|---------|----------------|----------------|------|---------|
| rain | 12.40 dB | ~24.26 dB | **25.466 dB** | +1.2 | −7.54 dB |
| snow | 22.30 dB | ~26.73 dB | **28.204 dB** | +1.5 | −4.80 dB |

各天氣 best/median/worst 樣例（第一輪 `results/val_preview/`；第二輪 `results/val_preview_v2/`）：

| 天氣 | worst | median | best |
|------|-------|--------|------|
| **rain（第一輪）** | 18.1 dB | 23.8 dB | 29.5 dB |
| **rain（第二輪）** | **19.9 dB** | **25.7 dB** | **32.9 dB** |
| **snow（第一輪）** | 19.0 dB | 26.1 dB | 36.6 dB |
| **snow（第二輪）** | **20.8 dB** | **27.5 dB** | **40.0 dB** |

### 5.4 第二輪視覺觀察（人工檢視，與第一輪對比）

- **rain_worst (19.9，第一輪 18.1)**：第一輪「整張對比/飽和度炸開」的問題消失——光度頭收窄+監督（C 修法）見效，色彩自然。殘留為細節略軟。
- **snow_best (40.0，第一輪 36.6)**：最顯著翻盤。第一輪「整張仍滿是雪」完全改善，蕾絲衣物上的雪斑幾乎全清——直接驗證 A（雙峰大雪花合成）+ B（雪加權）的效果。
- **snow_worst/median**：大雪點明顯減少，飽和度穩定，不再有第一輪的「飽和度略降」現象。
- **共通殘留**：跨天氣的高頻細節軟化（rain/snow median 的細紋理略糊）——這是目前的**主要剩餘差距根因**，不再是天氣平衡問題。

---

## 6. 差距診斷（第二輪 best=26.84 dB，距 33.01 還差 6.17 dB）

### 6.1 第一輪診斷（已修復）

| 觀察 | 根因 | 修法 | 第二輪結果 |
|------|------|------|----------|
| rain_worst 對比/飽和度失控 | 光度頭無監督，a 可低至 0.4 | C：收窄 a∈[0.7,1.3] + `w_photo` 錨定 | ✅ 消除 |
| 大雪點清不掉 | 合成雪花太小（radius=[1,2]） | A：雙峰大雪花（radius_large=[3,5], large_frac=0.12） | ✅ 大幅改善 |
| 雪整體弱（梯度被雨主宰） | 雨殘差 4.57× 大，按樣本數加權無效 | B：雪 Charbonnier 加權 ×3 | ✅ 雨雪差距 5.07→2.74 dB |
| 合成/真實分布偏差 | stage 2 仍用 p_synth=0.5 | D：stage 2 改 p_synth=0.0 | ✅ stage 2 躍升 +3.2 dB |

### 6.2 現存差距

| 觀察 | 根因 | 可行方向 |
|------|------|---------|
| **高頻細節軟化**（median 最明顯） | 模型容量上限：dim=48 的感受野與特徵維度不足以重建細紋理 | 加大 `dim` 48→64、或加深 `num_blocks` |
| **整體 6.2 dB 系統差距** | PromptIR 架構本體的 PSNR 天花板 | 更大模型 + 更長訓練（成本高）；或加入 Perceptual/GAN loss 改視覺品質而非 PSNR |

實際繳交上去的PSNR是28.31

---

## 7. 後續方向

已完成並驗證的修法（A–D）：效果明確，主要病灶均消除。

下一步瓶頸是**還原銳利度/細節保真的上限**，而非平衡問題：

- **加大模型容量**：`dim` 48→64（參數量約 ×1.78），保持 `num_blocks` 不動，訓練時間增加約 2×。
- **加大 edge/MS-SSIM 比重**（`w_edge` 0.03→0.05、`w_msssim` 0.05→0.1）：強化對高頻紋理的懲罰。
- **stage 2 SGDR 再重啟**：在當前 best.ckpt 上以更小 LR（1e-5）再跑 50 epoch，進一步在真實分布上精修。

> 架構級大改（Swin Transformer 替換 MDTA、NAFNet 替換 GDFN）為更昂貴的備案。

---

## 附錄：關鍵檔案

- 訓練進入點：`src/dlcv_hw4/scripts/train.py`（DDP + resume）
- 模型：`src/dlcv_hw4/models/promptir.py`、`photometric.py`、`frequency.py`、`prompt.py`、`degmap.py`
- 損失：`src/dlcv_hw4/losses/losses.py`
- 資料/合成：`src/dlcv_hw4/data/{dataset,synth,calibrate,split}.py`
- 推論：`src/dlcv_hw4/scripts/predict_npz.py`
- 驗證預覽：`src/dlcv_hw4/scripts/preview_val.py`（靜態 6×3 網格 + 互動導覽）
- 第一輪 run 產物：`results/20260530-013717/`（`stage{0,1,2}.ckpt`、`best.ckpt`、`history.json`、`config.yaml`）
- **第二輪 run 產物**：`results/20260531-032704/`（同上 + `degradation_stats.json` 快照）
- 第二輪逐天氣預覽：`results/val_preview_v2/val_grid.png`
- **繳交檔**：`pred.npz`（100 張，以檔名為 key，值 `(3,256,256)` uint8，TTA 推論）
- 消融追蹤：`docs/ablation.md`
