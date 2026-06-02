# PromptIR 雨/雪還原 v3：加大模型容量（dim=64）

> 第三輪重訓。承接 v2（`docs/training-and-results.md`，dim=48，best val PSNR=26.84 dB），
> 針對 v2 診斷出的主要剩餘差距「高頻細節軟化」加大模型容量 `dim` 48→64。
> 本文件記錄 v3 的動機、VRAM 實測與 batch 重調、TTA 消融負結果，以及（待填）訓練結果。
>
> **狀態：完成**（run dir `results/20260601-032235`，2026-06-01 啟動，stage2 ep60 停訓）。
> private test PSNR = **28.53 dB**（4-flip TTA，2026-06-02 繳交）。

---

## 1. 動機：為什麼是 dim 48→64

v2 已消除四大病灶（雨雪不平衡、大雪點、光度失控、合成/真實分布偏差），best val
PSNR 從 25.5→26.84 dB。v2 報告 §6.2 診斷出**剩餘差距不再是天氣平衡，而是高頻細節軟化**：

| 觀察 | 根因 | v3 對策 |
|------|------|---------|
| median 樣本的細紋理略糊 | `dim=48` 的特徵維度/感受野不足以重建細紋理 | **加大 `dim` 48→64** |
| 整體系統性 ~6 dB 差距 | PromptIR 架構本體 PSNR 天花板 | 更大模型 + 同等訓練（本輪）；架構級大改為更貴備案 |

**設計原則：除了 `dim`，其餘全部對齊 v2**（schedule 100/50/100 ep、等效 batch 16、loss
權重、A/B/C/D 修法、p_synth 排程），確保 v3 vs v2 的 PSNR 差異**只歸因於模型容量**。

---

## 2. 模型容量變化

| | v2 (dim=48) | v3 (dim=64) | 倍率 |
|---|---|---|---|
| `dim` | 48 | 64 | ×1.33（線性） |
| 參數量 | ~35.6 M | **52.92 M** | **×1.49** |

> 參數量只 ×1.49（非 dim² 的 ×1.78）：MDTA/GDFN 的 depthwise conv 對 `dim` 為線性、
> 加上固定大小的 `prompt_param`、classifier 等非平方項。故成本比純平方縮放樂觀。

---

## 3. VRAM 實測與 batch 重調

### 3.1 背景：v2 的 batch 是「救火值」

v2 報告 §3 問題 #6：stage0→1 切換時 OOM——**容器外孤兒進程佔 GPU0 3.7 GB**（host PID，
容器內殺不掉），patch 升 192 後僅差 72 MB。當時被迫把 stage1 由 `2×4` 降成 `1×8`（等效
batch 不變但慢約 2 倍）。

v3 啟動前確認**兩張 3080Ti（12 GB）已無孤兒進程**，free≈11.5 GB/卡，故重新實測。

### 3.2 探針方法（`scripts/probe_vram.py`）

忠實複現訓練記憶體路徑：在 `dim=64` 下，對每個 stage 的 `(patch, loss_stage)` 組態，
跑 AMP autocast forward → `CombinedLoss` → backward → AdamW step（≥2 步取穩態峰值），
逐一加大 batch 直到超過設定上限或 OOM，記錄 `max_memory_allocated`。

### 3.3 實測結果（每卡峰值 MiB，ceiling 11000）

| stage | patch | loss_stage | batch 掃描（峰值 MiB） | 採用 |
|-------|-------|-----------|----------------------|------|
| 0 | 128 | 1 | bs1:2904 / bs2:5108 / bs3:7285 / **bs4:9464** / bs6:OOM | **4×2** |
| 1 | 192 | 1 | bs1:5612 / **bs2:10573** / bs3:OOM | **2×4** |
| 2 | 256 | 2 | **bs1:9361** / bs2:OOM | **1×8** |

### 3.4 重調後 batch（`configs/retrain_dim64.yaml`）

| stage | patch | v2 (dim48) | **v3 (dim64)** | 等效 batch | 變化 |
|-------|-------|-----------|---------------|-----------|------|
| 0 | 128 | 4×2 | 4×2 | 16 | 不變 |
| 1 | 192 | 1×8 | **2×4** | 16 | accum 砍半，stage1 約 2× 快 ✅ |
| 2 | 256 | 1×8 | 1×8 | 16 | patch256 bs2 直接 OOM，強制 |

> stage1 bs2 峰值 10.6 GB / free 11.5 GB，headroom ~1 GB。啟動加
> `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 降碎片；若 DDP 啟動即 OOM，
> 退回 `{batch:1, accum:8}`（fallback 已註明於 config）。

### 3.5 啟動實測（stage0）

DDP 雙卡起訓正常：GPU0 10.1 GB / GPU1 9.8 GB（bs4 確認塞得下，各約 1.8 GB headroom）。

---

## 4. TTA 消融負結果（已驗證並 commit）

衝 PSNR 的常見零重訓技巧是「測試期增強（TTA）的 self-ensemble」。v3 順帶驗證了一個
**天氣分流幾何 self-ensemble** 的假設，結論為**否決**，記於此供報告與後人參考。

**假設**：雪是各向同性退化，TTA 加入 90° 轉置視圖（x8）應比純翻轉（x4）更佳；雨保留
垂直雨條先驗仍用 x4。以 prompt 分類頭、保守門檻 `P(snow)>0.7` 分流。

**實測**（`scripts/bench_tta.py`，val 160 張，**v2** best.ckpt，mean PSNR dB）：

| mode | rain | snow | overall |
|------|------|------|---------|
| none（無 TTA） | 25.47 | 28.20 | 26.84 |
| flip4（x4 翻轉） | 26.09 | 28.51 | **27.30**（+0.47） |
| geo（雨 x4 / 雪 x8） | 26.09 | **28.46** | 27.28（+0.44） |

**結論：否決。** 轉置視圖讓雪 mean **降 0.05 dB**。根因不是退化各向同性與否，而是**模型
訓練分布**——訓練刻意排除 90° 旋轉，且自然影像有方向先驗（天空/重力），故轉置任何影像
對模型都是 OOD。保守門檻成功保護雨類（rain 兩模式完全相同，無誤判傷害）。

> **繳交維持 4-flip TTA**（`predict_npz` 用 `tta_forward`）。x4 的 +0.47 dB 增益 v2 繳交檔
> 已吃到；geo 機制（`engine/inference.py` 的 `self_ensemble_forward`/`choose_views`）保留供記錄。
> 詳見 `docs/ablation.md` row 8/8b。

---

## 5. 訓練結果

### 5.1 各階段 val PSNR（EMA，256px 真實配對）

| stage | patch | epochs | val PSNR | rain | snow | 雨雪差距 | vs v2 |
|-------|-------|--------|----------|------|------|---------|-------|
| 0 | 128 | 100 | 23.079 | 20.897 | 25.260 | 4.36 | +0.16（v2: 22.92） |
| 1 | 192 | 50 | 23.681 | 21.805 | 25.558 | 3.75 | +0.06（v2: 23.62） |
| 2 | 256 | 60* | **27.037** | 25.796 | 28.278 | 2.48 | **+0.20**（v2: 26.84） |

> *stage2 於 ep60 停訓（原計畫 100 ep），以趕 v4 實驗排程。val_every=10，ep60 為最後 val 點。

### 5.2 逐天氣對比（v2 vs v3，val PSNR）

| 天氣 | v2 best.ckpt | v3 best.ckpt | 提升 | 距 33 dB |
|------|-------------|-------------|------|---------|
| rain | 25.466 | 25.796 | +0.330 | 7.20 |
| snow | 28.204 | 28.278 | +0.074 | 4.72 |

> dim 48→64（+49% 參數）帶來 +0.20 dB overall、rain +0.33 / snow +0.07。
> 雨的改善大於雪，與「dim 不足以重建細雨條」的假設一致；雪已在 v2 接近飽和。

### 5.3 private test PSNR（繳交結果）

| | val PSNR | private PSNR | gap |
|--|----------|-------------|-----|
| v3 best.ckpt + 4-flip TTA | 27.037 | **28.53** | +1.49 |

gap 主要來自：(1) 4-flip TTA 在 test set 增益約 +0.5 dB（參考 v2 TTA 消融）；(2) val/test 分布差異。

### 5.4 視覺觀察

- dim=64 對高頻細節有改善，但 +0.20 dB 增益有限，顯示容量並非主要瓶頸。
- 真正瓶頸診斷為：(1) 雨場景多樣性僅 300 個獨特背景；(2) 舊合成（霧化模型）與真實分布偏差大。
  → 引發 v4：修正合成策略而非再加大容量。

---

## 6. 後續方向（依 v3 結果再定）

- 若 dim=64 顯著改善細節 → 評估是否值得再加深 `num_blocks` 或續加 `dim`（成本/收益）。
- 若改善有限 → 回到 v2 §7 的其他路線：加重 edge/MS-SSIM、stage2 SGDR 再重啟、
  decoder 插入 FrequencyBlock（對齊 SFHformer 的每層頻域融合思路）。
- 架構級備案（Swin 替換 MDTA、NAFNet 替換 GDFN）成本最高，列為最後選項。

---

## 附錄：v3 關鍵檔案

- 訓練 config：`configs/retrain_dim64.yaml`（dim=64 + VRAM 重調 batch）
- VRAM 探針：`scripts/probe_vram.py`
- TTA 對比工具：`scripts/bench_tta.py`
- v3 run 產物：`results/20260601-032235/`（`stage{0,1,2}.ckpt`、`best.ckpt`、`history.json`、`config.yaml`）
- v2 完整報告（對照基準）：`docs/training-and-results.md`
- 消融追蹤：`docs/ablation.md`
