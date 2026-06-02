# 雨/雪退化合成重設計（synth.py）

> 設計文件。承接 HW4 PromptIR 還原的鑑識結論：dim=64 容量加大幾乎無效（+0.3 dB），
> 真正瓶頸在「雨」的資料/合成品質，且經目視確認**雨、雪的合成都與真實退化嚴重不符**。
> 目標：重做 `synth.py` 的退化合成，讓合成雨/雪在視覺上貼近真實，作為改善 stage0/1
> 預訓練（及 `cross_weather` 為雨提供場景多樣性）的基礎。

---

## 1. 背景與動機（鑑識結論）

- **不是容量瓶頸**：dim 48→64（×1.49 參數）只換到 +0.3 dB。
- **雨的場景多樣性嚴重不足**：1600 clean 檔僅 **300 個唯一場景**（每場景 5–6 個雨變體；
  以 MD5 對 clean 內容分組驗證，見 `data/split.py`）；雪則 1600 個唯一場景（1:1）。
  → `cross_weather` 合成把雨套到雪的 1600 個多樣背景，是雨唯一的多樣性來源；**不可關閉合成**。
- **真實退化結構（量測 + 目視）：**
  - 雨 = **長、密、連續、粗細一致的近垂直雨條** + **輕微全域抬亮**（degraded−clean 逐通道
    中位數 +44，無色偏；去條後底圖仍 +28，故抬亮為真）。
  - 雪 = **細小、稀疏、半透明的圓形雪點**（中位數僅 +1~+8，極輕；部分圖幾乎無退化）。
- **現有合成的缺陷（real_vs_synth 目視）：**
  - 雨條：短、散、分離的劃痕（`render_rain` 用稀疏種子做短運動模糊）→ 與真實的長密雨條差很多。
  - 雪花：**又大又方的不透明白塊**（`render_snow` 塗矩形 `layer[y0:y1,x0:x1]`，且 v2 大雪花
    radius 3–5 更糟）→ 與真實的小圓透明雪點差很多。
  - photometric：純加法 `degraded=base+layer`，雪花/雨條塗死、不透明；雨非雨區過度死白、掉飽和。

---

## 2. 目標與成功標準

- **目標**：`synth.py` 合成的雨/雪在視覺上貼近真實 degraded 影像。
- **方法**：**資料驅動初值（A）+ 目視迭代微調（B）**。先用真實統計設初值，再由使用者一張一張
  帶著調到正確，換圖續調。純統計已證明不足（原校正即統計法），故必須有人在迴圈。
- **成功標準**：用調好的參數跑多張 `real_vs_synth_{rain,snow}.png` 對照，雨條長密一致、雪花小圓
  半透明、非退化區飽和度/對比與真實相當，且**泛化**（非只 overfit 調過的少數圖）。
- **非目標（本階段不做）**：重訓模型、改模型架構、改光度頭。synth 改好並目視確認後，
  重訓與否是後續另一個決定。

---

## 3. 範圍

`src/dlcv_hw4/data/synth.py`：
- `render_rain` → R1 顯式平行線段
- `render_snow` → S1 抗鋸齒圓形柔邊雪花
- 合成核心 → 純加法改 **alpha-over 半透明合成**
- `apply_photometric` → a/b 外露為 per-weather 可調參數
- 新增 `src/dlcv_hw4/scripts/tune_synth.py`（B 階段調參引擎）
- 參數落地：**擴充既有 `degradation_stats.json`**（新增 streak/flake/photometric 子欄位），
  維持單一來源、`dataset.py` 不需載入新檔
- 選做：`data/calibrate.py` 改背景（無雨條）像素重擬合，提供乾淨 a,b 初值

**介面不變**：`synthesize(clean, weather, stats, rng) → (degraded, mask)` 簽章不變，
`stats` 仍為載入的 `degradation_stats.json`（內含新參數），故 `dataset.py` 無需改動；
`mask` 回傳 `degraded − base` 的灰階加性殘差（與真實分支 `dataset.py` 的 deg_map 定義一致）。

---

## 4. 合成數學（統一兩天氣）

```
base      = apply_photometric(clean, a, b)        # 全域輕抬亮/降對比
layer, α  = render_rain / render_snow(...)        # 亮度層(近白) + 每像素 alpha
degraded  = (1 − α)·base + α·layer                # alpha-over，半透明
mask      = degraded − base（灰階加性殘差）       # 供 deg_map 輔助監督，與真實分支 dataset.py 一致
```
- `layer`：雨條/雪花顏色，近白（可微調亮度/色溫）。
- `α`：每像素不透明度 ∈ [0,1]，0=純背景、1=純白；多筆退化取 α 最大值疊合。
- α 為**核心可調參數**，控制「半透明程度」——直接回應「真實雪花蠻透明」。

---

## 5. 元件設計

### 5.1 R1 雨條渲染 `render_rain(rng, h, w, params) → (layer, α)`

**行為：**
1. 取樣 `n_dir`（1–3）個全域方向，角度 ∈ [−`angle_deg`, +`angle_deg`]（離垂直）。
2. **整張圖取樣一次固定 `width`**（同圖雨條粗細一致）。
3. 畫 `density` 決定數量的平行線段：每條隨機起點、長度 ∈ [`len_min`,`len_max`]（長）、
   沿全域角度、用該圖 `width`、垂直線方向高斯柔邊（抗鋸齒）。
4. 每條 α 半透明、亮度近白。

**可調參數與初值：**

| 參數 | 意義 | 初值 |
|------|------|------|
| `n_dir` | 同圖方向數 | 1–2 |
| `angle_deg` | 離垂直最大角 | 15 |
| `density` | 雨條條數/密度 | 高（目標長密） |
| `len_min,len_max` | 長度範圍(px) | 40–120 |
| `width` | 粗細(px，**同圖固定**) | **≈5**（使用者初值，B 再調） |
| `opacity` | peak α | **中高**（使用者初值） |
| `brightness` | 雨條亮度(近白) | 高 |
| `len_jitter,bright_jitter` | 長度/亮度變異 | 小 |

**渲染法**：逐條在 bounding box 內以「點到線段距離 → 垂直方向高斯」算 α，向量化；多條取 α max。

### 5.2 S1 雪花渲染 `render_snow(rng, h, w, params) → (layer, α)`

**行為：**
1. 取樣 `density` 決定數量的雪花位置。
2. 每個雪花為**抗鋸齒圓形高斯點**（取代方塊）；半徑多數小、少數略大。
3. 每個雪花 α **半透明偏低**（真實雪花透明），亮度近白。

**可調參數與初值：**

| 參數 | 意義 | 初值 |
|------|------|------|
| `density` | 雪花數量/密度 | 稀疏（真實雪極輕） |
| `radius_small` | 小雪花半徑(px) | 0.5–2 |
| `radius_large` | 大雪花半徑(px) | 3–4（非大方塊） |
| `large_frac` | 大雪花比例 | 0.05–0.1 |
| `opacity` | peak α | **低–中（半透明）** |
| `brightness` | 雪花亮度(近白) | 高 |
| `softness` | 高斯柔邊程度 | 中 |

### 5.3 Photometric `apply_photometric(clean, a, b)`

- 維持 `a·clean + b`，但 **a、b 外露為 per-weather 可調參數**（雨/雪各一組，獨立調）。
- 初值用**背景（無退化層）像素重擬合**，避免 b 被退化像素帶高（疑似重複計算）。
- 預期：雨 a<1（輕降對比）、b 輕抬亮；雪 ≈ (1, 0)。
- 「過度死白/掉飽和」由調低雨的 b 直接解決，與雨條密度解耦。

---

## 6. 參數結構（per-weather，擴充 `degradation_stats.json`）

在既有 `degradation_stats.json` 的 `rain`/`snow` 下擴充（保留舊 `a`/`b` 統計供參考/初值）：
```
{
  "rain": { "photometric": {a, b},
            "streak": {n_dir, angle_deg, density, len_min, len_max, width, opacity, brightness, len_jitter, bright_jitter} },
  "snow": { "photometric": {a, b},
            "flake":  {density, radius_small:[lo,hi], radius_large:[lo,hi], large_frac, opacity, brightness, softness} }
}
```
`tune_synth.py` 直接讀寫此檔；`dataset.py` 載入後原樣傳給 `synthesize` 的 `stats`。

---

## 7. 調參工具與工作流 `scripts/tune_synth.py`

- 讀 `degradation_stats.json`，在指定（天氣 + clean idx）上合成，與真實 degraded **並排存 PNG**。
- 迴圈：render → 貼圖 → 使用者回饋（更密/更細/更透/降 b…）→ 改參數 → 重 render → 換圖續調。
- 各參數即時可改，雨/雪、photometric/退化層互相解耦，逐項調不互相干擾。

---

## 8. 驗證

- **目視**：多張 `real_vs_synth_{rain,snow}.png`，確認長密一致雨條、小圓半透明雪花、
  非退化區飽和度/對比相當，且泛化（換未調過的圖仍合理）。
- **統計輔助**：合成的 degraded−clean 逐通道中位數、affine R²、低/高頻分解，與真實量測對齊
  （雨 ~+44 抬亮、長密高頻；雪極輕、小高頻）。

---

## 9. 落地與後續

- 收斂參數寫入 `degradation_stats.json` 的新子欄位；`synthesize` 經 `stats` 取用。
- 舊 `a`/`b` 頂層統計保留（供初值/參考），新 `photometric`/`streak`/`flake` 子欄位為運行來源。
- synth 改好後，重訓與否為後續決定（屆時 stage0/1 將以逼真雨/雪 + cross_weather 多樣背景預訓練）。

---

## 附錄：關鍵檔案

- 合成：`src/dlcv_hw4/data/synth.py`
- 校正（選做重擬合）：`src/dlcv_hw4/data/calibrate.py`
- 調參工具：`src/dlcv_hw4/scripts/tune_synth.py`（新增）
- 參數：`degradation_stats.json`（擴充 streak/flake/photometric 子欄位）
- 資料切分（場景分組依據）：`src/dlcv_hw4/data/split.py`
- 鑑識記憶：`hw4-rain-data-bottleneck`（雨 300 場景 + 合成結構錯）
