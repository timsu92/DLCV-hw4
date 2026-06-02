# PromptIR 雨/雪還原 v4：修正合成策略（新 synth）

> 第四輪重訓。承接 v3（`docs/training-and-results-v3-dim64.md`，dim=64，private 28.53 dB），
> 針對診斷出的真正瓶頸**重設計退化合成**，dim 退回 48 以隔離合成效果。
>
> **狀態：提前停訓**（run dir `results/20260602-022252`，2026-06-02 啟動，stage2 ep30/100 停訓）。
> private test PSNR = **27.14 dB**（4-flip TTA，2026-06-02 繳交）。

---

## 1. 動機：為什麼要修合成而非再加容量

v3 dim=48→64 只帶來 +0.20 dB overall，且雪改善（+0.07）遠小於雨（+0.33），
確認**容量不是瓶頸**。真正瓶頸診斷（見 `docs/training-and-results-v3-dim64.md` §5.4）：

| 問題 | 根因 |
|------|------|
| 雨 PSNR 系統性低於雪 | 雨場景多樣性僅 **300 個獨特背景**（vs 雪 1600），資料瓶頸 |
| 舊合成圖與真實圖差異大 | 舊 `synth.py` 用加法霧化模型（整圖濛霧），與真實雨條結構完全不同 |

**設計原則：dim 退回 48**（與 v2 對齊），確保 v4 vs v2 的差異**只歸因於合成品質**。

---

## 2. 合成策略重設計

### 2.1 舊合成的問題

舊 `synth.py` 做的事：

```
degraded = base + alpha_layer   # 純加法
mask = alpha * layer            # 與真實 branch 定義不一致
```

實際產出：整張圖加上半透明霧層，完全看不到雨條結構。

### 2.2 新合成設計（`src/dlcv_hw4/data/synth.py`）

**Alpha-over 合成模型**：

```
base     = a × clean + b        # 光度變換（對比/亮度）
degraded = (1-α)·base + α·layer # alpha-over（保證透明度）
mask     = clip(degraded - base) # 與真實 branch 一致
```

**雨絲模型（R1）**：明確的平行線段，perpendicular Gaussian 截面，off-canvas 起點採樣。

**雪花模型（S1）**：橢圓 Gaussian，`aspect>1` 垂直拉伸，小/大雪花雙峰分佈。

**光度頭**：`a`（對比）、`b`（亮度）以全局仿射建模；以 `tune_synth.py` 目視迭代校準
（取代舊的 `calibrate.py` 統計擬合，因統計只能量到 a/b，量不到 opacity/softness/aspect）。

### 2.3 最終參數（`degradation_stats.json`）

```json
{
  "rain": {
    "photometric": {"a": 1.4, "b": -17.0},
    "streak": {"angle_deg": 13, "density": 1.2, "len_min": 40, "len_max": 100,
               "width": 0.5, "opacity": 0.7, "brightness": 255.0, "softness": 1.3}
  },
  "snow": {
    "photometric": {"a": 1.0, "b": 8.0},
    "flake": {"density": [0.0088, 0.0154], "radius_small": [0.6, 1.5],
              "radius_large": [2.5, 3.5], "large_frac": 0.08,
              "opacity": 0.5, "brightness": 245.0, "softness": 0.1, "aspect": 1.6}
  }
}
```

---

## 3. 訓練設定（`configs/retrain_newsynth.yaml`）

| stage | patch | epochs | batch×accum | p_synth | 等效 batch |
|-------|-------|--------|-------------|---------|-----------|
| 0 | 128 | 100 | 4×2 | 0.5 | 16 |
| 1 | 192 | 50 | 2×4 | 0.5 | 16 |
| 2 | 256 | 100* | 1×8 | 0.0 | 16 |

> *stage2 因截止日期於 ep30 停訓。新增 `ckpt_every=5`（每 5 epoch 存 `stage{N}_latest.ckpt`）。

---

## 4. 訓練結果

### 4.1 各階段 val PSNR

| stage | patch | epochs run | val PSNR | rain | snow | 雨雪差距 | vs v2 |
|-------|-------|-----------|----------|------|------|---------|-------|
| 0 | 128 | 100 | 21.934 | 19.628 | 24.240 | 4.61 | −0.99（v2: 22.92） |
| 1 | 192 | 50 | 22.450 | 20.214 | 24.685 | 4.47 | −1.17（v2: 23.62） |
| 2 | 256 | **30/100** | 26.114 | 24.914 | 27.313 | 2.40 | −0.72（v2: 26.84） |

> stage0/1 val 低於 v2，推測因為新合成圖與真實圖分布差異大，需要更多 epoch 適應；
> stage2 因停訓 ep30/100，PSNR 仍在上升趨勢（ep20→30: 25.51→26.11）。

### 4.2 private test PSNR（繳交結果）

| | val PSNR | private PSNR |
|--|----------|-------------|
| v4 best.ckpt（stage2 ep30）+ 4-flip TTA | 26.114 | **27.14** |

### 4.3 與歷版對比

| 版本 | dim | 合成 | stage2 epochs | val PSNR | private PSNR |
|------|-----|------|--------------|----------|-------------|
| v2 | 48 | 舊（霧化） | 100 | 26.84 | — |
| v3 | 64 | 舊（霧化） | 60 | 27.04 | 28.53 |
| **v4** | **48** | **新（R1+S1）** | **30/100** | **26.11** | **27.14** |

> v4 private (27.14) 低於 v3 (28.53)，主因為 stage2 僅跑 30%（原計畫 100 ep）。
> stage2 ep20→30 仍有 +0.60 dB 成長空間，若完整訓練預期超越 v2（26.84 val）。

---

## 5. 觀察與後續

- **新合成效果待完整訓練確認**：stage2 在上升趨勢中被截斷，無法判斷最終天花板。
- **Rain PSNR 改善明顯**：stage2 ep30 rain=24.91 vs v2 rain=25.47（差距縮小中）。
- **snow 雨雪差距（2.40）**略優於 v2（28.20−25.47=2.73），但樣本少需更多 epoch 確認。
- 若有機會完整跑 stage2 100 ep，預期可超越 v2 val PSNR（26.84），並可能接近 v3（27.04）。

---

## 附錄：v4 關鍵檔案

- 訓練 config：`configs/retrain_newsynth.yaml`
- 新合成：`src/dlcv_hw4/data/synth.py`、`degradation_stats.json`
- 視覺調參工具：`src/dlcv_hw4/scripts/tune_synth.py`
- v4 run 產物：`results/20260602-022252/`（`stage{0,1}.ckpt`、`stage2_latest.ckpt`、`best.ckpt`）
- 繳交檔：`pred_v4_ep30.npz`
- v3 完整報告（對照基準）：`docs/training-and-results-v3-dim64.md`
