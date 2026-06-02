# 雨/雪退化合成重設計 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 重做 `synth.py` 的雨/雪退化合成，讓合成在視覺上貼近真實退化（長密一致半透明雨條、小圓半透明雪花、輕量光度層），並提供目視調參工具。

**Architecture:** `render_rain` 改顯式平行線段、`render_snow` 改抗鋸齒圓形雪花，兩者回傳 `(layer, alpha)`；`synthesize` 以 alpha-over `(1−α)·base+α·layer` 取代純加法；photometric a/b 改 per-weather 純量；新增 `tune_synth.py` 做資料驅動初值 + 目視迭代。參數擴充進 `degradation_stats.json`，`synthesize` 簽章與 `dataset.py` 不變。

**Tech Stack:** Python、NumPy、Pillow、matplotlib、pytest。

---

## File Structure

- `src/dlcv_hw4/data/synth.py` — 改 `render_rain`/`render_snow`/`synthesize`，新增 `_add_streak`/`_add_flake`，移除 `sample_ab`/`render_rain_layer`，`apply_photometric` 保留。
- `degradation_stats.json` — 在 `rain`/`snow` 下新增 `photometric`/`streak`/`flake` 子欄位（初值）。
- `src/dlcv_hw4/scripts/tune_synth.py` — 新增調參引擎（render 真實 vs 合成對照 PNG）。
- `tests/data/test_synth_rain.py`、`test_synth_snow.py`、`test_synth_compose.py`、`test_synth_photometric.py` — 更新對應新 API。

設計原則：渲染基元（`_add_streak`/`_add_flake`）與組裝（`render_*`）與合成（`synthesize`）職責分離，皆可獨立測試。

---

## Task 1: R1 雨條渲染基元 `_add_streak`

**Files:**
- Modify: `src/dlcv_hw4/data/synth.py`
- Test: `tests/data/test_synth_rain.py`

- [ ] **Step 1: 改寫測試（失敗）**

取代 `tests/data/test_synth_rain.py` 全部內容：

```python
import numpy as np
from dlcv_hw4.data.synth import _add_streak


def test_add_streak_consistent_width_and_alpha_range():
    alpha = np.zeros((64, 64), np.float32)
    # 垂直線段（angle=0），width=5，opacity=1
    _add_streak(alpha, x0=32, y0=10, length=40, angle_deg=0, width=5.0, opacity=1.0)
    assert 0.0 <= alpha.min() and alpha.max() <= 1.0
    assert alpha.max() > 0.9  # 線心接近 opacity
    # 在線段中段量水平剖面寬度（alpha>0.5 的像素數）≈ width
    row = alpha[30, :]
    half = (row > 0.5).sum()
    assert 3 <= half <= 7  # width=5 附近


def test_add_streak_vertical_is_columnar():
    alpha = np.zeros((64, 64), np.float32)
    _add_streak(alpha, x0=32, y0=5, length=50, angle_deg=0, width=2.0, opacity=1.0)
    # 縱向線段：列方向能量集中在少數欄
    col_energy = alpha.sum(axis=0)
    assert col_energy.std() > alpha.sum(axis=1).std()
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `python -m pytest tests/data/test_synth_rain.py -q`
Expected: FAIL（`_add_streak` 不存在 / ImportError）

- [ ] **Step 3: 實作 `_add_streak`**

在 `synth.py` 加入（放在 `apply_photometric` 之後）：

```python
def _add_streak(alpha, x0, y0, length, angle_deg, width, opacity):
    """在 alpha 場 (H,W) 上疊一條雨條：沿角度線段，垂直方向高斯柔邊，取 max 合成。

    angle_deg 為離垂直角度（0=正垂直）。就地修改 alpha。
    """
    h, w = alpha.shape
    theta = np.deg2rad(angle_deg)
    dx, dy = np.sin(theta), np.cos(theta)          # 方向（離垂直）
    x1, y1 = x0 + dx * length, y0 + dy * length
    pad = int(width * 2 + 2)
    xlo = max(0, int(min(x0, x1)) - pad); xhi = min(w, int(max(x0, x1)) + pad)
    ylo = max(0, int(min(y0, y1)) - pad); yhi = min(h, int(max(y0, y1)) + pad)
    if xlo >= xhi or ylo >= yhi:
        return
    ys, xs = np.mgrid[ylo:yhi, xlo:xhi]
    vx, vy = x1 - x0, y1 - y0
    seg2 = vx * vx + vy * vy + 1e-6
    t = np.clip(((xs - x0) * vx + (ys - y0) * vy) / seg2, 0.0, 1.0)
    px, py = x0 + t * vx, y0 + t * vy
    dist2 = (xs - px) ** 2 + (ys - py) ** 2
    a = opacity * np.exp(-dist2 / (2.0 * (width / 2.0) ** 2))
    sub = alpha[ylo:yhi, xlo:xhi]
    np.maximum(sub, a, out=sub)
```

- [ ] **Step 4: 跑測試確認通過**

Run: `python -m pytest tests/data/test_synth_rain.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/dlcv_hw4/data/synth.py tests/data/test_synth_rain.py
git commit -m "feat(synth): R1 explicit rain streak primitive (_add_streak)"
```

---

## Task 2: R1 `render_rain` 組裝

**Files:**
- Modify: `src/dlcv_hw4/data/synth.py`
- Test: `tests/data/test_synth_rain.py`

- [ ] **Step 1: 加測試（失敗）**

在 `tests/data/test_synth_rain.py` 末尾追加：

```python
from dlcv_hw4.data.synth import render_rain

_RAIN_P = {"n_dir": [1, 2], "angle_deg": 15, "density": 0.6,
           "len_min": 40, "len_max": 120, "width": 5.0,
           "opacity": 0.7, "brightness": 240.0,
           "len_jitter": 0.2, "bright_jitter": 0.1}


def test_render_rain_returns_layer_and_alpha():
    layer, alpha = render_rain(np.random.default_rng(0), 128, 128, _RAIN_P)
    assert layer.shape == (128, 128) and alpha.shape == (128, 128)
    assert 0.0 <= alpha.min() and alpha.max() <= 1.0
    assert alpha.mean() > 0.0           # 有雨
    assert abs(layer - 240.0).max() < 1e-3  # 近白亮度層


def test_render_rain_denser_with_higher_density():
    p_lo = dict(_RAIN_P, density=0.2)
    p_hi = dict(_RAIN_P, density=1.5)
    _, a_lo = render_rain(np.random.default_rng(3), 128, 128, p_lo)
    _, a_hi = render_rain(np.random.default_rng(3), 128, 128, p_hi)
    assert (a_hi > 0.3).mean() > (a_lo > 0.3).mean()
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `python -m pytest tests/data/test_synth_rain.py -q`
Expected: FAIL（`render_rain` 簽章/行為不符；舊版回傳單一 layer）

- [ ] **Step 3: 取代 `render_rain`、移除 `render_rain_layer`**

刪除舊 `render_rain_layer` 與舊 `render_rain`，改為：

```python
def render_rain(rng, h, w, params):
    """R1 顯式平行雨條。回傳 (layer(H,W) 近白亮度, alpha(H,W) 0-1)。

    同圖共用固定 width（粗細一致）；多方向各畫 density 決定數量的長線段。
    """
    alpha = np.zeros((h, w), np.float32)
    n_dir = int(rng.integers(params["n_dir"][0], params["n_dir"][1] + 1))
    width = float(params["width"])                         # 同圖固定粗細
    n = max(1, int(params["density"] * h * w / max(params["len_max"], 1)))
    lj = params.get("len_jitter", 0.0)
    bj = params.get("bright_jitter", 0.0)
    for _ in range(n_dir):
        angle = float(np.clip(rng.uniform(-params["angle_deg"], params["angle_deg"]), -15, 15))
        for _ in range(n):
            x0 = rng.uniform(0, w)
            y0 = rng.uniform(0, h)
            length = rng.uniform(params["len_min"], params["len_max"]) * (1.0 - lj * rng.random())
            opacity = params["opacity"] * (1.0 - bj * rng.random())
            _add_streak(alpha, x0, y0, length, angle, width, opacity)
    layer = np.full((h, w), float(params["brightness"]), np.float32)
    return layer, alpha
```

- [ ] **Step 4: 跑測試確認通過**

Run: `python -m pytest tests/data/test_synth_rain.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/dlcv_hw4/data/synth.py tests/data/test_synth_rain.py
git commit -m "feat(synth): R1 render_rain (parallel streaks, layer+alpha)"
```

---

## Task 3: S1 雪花渲染（`_add_flake` + `render_snow`）

**Files:**
- Modify: `src/dlcv_hw4/data/synth.py`
- Test: `tests/data/test_synth_snow.py`

- [ ] **Step 1: 取代測試（失敗）**

取代 `tests/data/test_synth_snow.py` 全部內容：

```python
import numpy as np
from dlcv_hw4.data.synth import _add_flake, render_snow

_SNOW_P = {"density": [0.004, 0.008], "radius_small": [0.8, 2.0],
           "radius_large": [3.0, 4.0], "large_frac": 0.08,
           "opacity": 0.5, "brightness": 245.0, "softness": 0.5}


def test_add_flake_is_round_not_square():
    alpha = np.zeros((41, 41), np.float32)
    _add_flake(alpha, cy=20, cx=20, radius=6.0, opacity=1.0, softness=0.5)
    # 圓形沿距離單調遞減：軸上距心 r 的點應比對角距心 r*sqrt2（更遠）的點亮；
    # 方塊則角落仍在框內、不會更暗。
    axis = alpha[20, 26]      # 距心 6
    corner = alpha[26, 26]    # 距心 6*sqrt2 ≈ 8.49（更遠）
    assert axis > corner + 1e-3


def test_add_flake_alpha_range():
    alpha = np.zeros((21, 21), np.float32)
    _add_flake(alpha, cy=10, cx=10, radius=3.0, opacity=0.5, softness=0.5)
    assert 0.0 <= alpha.min() and alpha.max() <= 0.5 + 1e-6
    assert alpha[10, 10] > 0.4    # 心最亮


def test_render_snow_sparse_layer_alpha():
    layer, alpha = render_snow(np.random.default_rng(0), 64, 64, _SNOW_P)
    assert layer.shape == (64, 64) and alpha.shape == (64, 64)
    assert 0.0 <= alpha.min() and alpha.max() <= _SNOW_P["opacity"] + 1e-6
    assert (alpha > 0.2).mean() < 0.3   # 稀疏
    assert alpha.max() > 0.0            # 有雪
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `python -m pytest tests/data/test_synth_snow.py -q`
Expected: FAIL（`_add_flake` 不存在；`render_snow` 回傳單一 layer）

- [ ] **Step 3: 實作 `_add_flake`、取代 `render_snow`**

刪除舊 `render_snow`，加入：

```python
def _add_flake(alpha, cy, cx, radius, opacity, softness):
    """在 alpha 場上疊一個圓形高斯雪花，取 max 合成。就地修改 alpha。"""
    h, w = alpha.shape
    pad = int(radius * 2 + 2)
    ylo = max(0, int(cy) - pad); yhi = min(h, int(cy) + pad)
    xlo = max(0, int(cx) - pad); xhi = min(w, int(cx) + pad)
    if ylo >= yhi or xlo >= xhi:
        return
    ys, xs = np.mgrid[ylo:yhi, xlo:xhi]
    dist2 = (ys - cy) ** 2 + (xs - cx) ** 2
    sigma = radius * (0.5 + softness)
    a = opacity * np.exp(-dist2 / (2.0 * sigma ** 2))
    sub = alpha[ylo:yhi, xlo:xhi]
    np.maximum(sub, a, out=sub)


def render_snow(rng, h, w, params):
    """S1 抗鋸齒圓形雪花。回傳 (layer(H,W) 近白, alpha(H,W) 0-1)。"""
    alpha = np.zeros((h, w), np.float32)
    n = int(rng.uniform(*params["density"]) * h * w)
    large_frac = params.get("large_frac", 0.0)
    softness = params.get("softness", 0.5)
    for _ in range(n):
        cy = rng.uniform(0, h)
        cx = rng.uniform(0, w)
        if large_frac > 0 and rng.random() < large_frac:
            r = rng.uniform(*params["radius_large"])
        else:
            r = rng.uniform(*params["radius_small"])
        _add_flake(alpha, cy, cx, r, params["opacity"], softness)
    layer = np.full((h, w), float(params["brightness"]), np.float32)
    return layer, alpha
```

- [ ] **Step 4: 跑測試確認通過**

Run: `python -m pytest tests/data/test_synth_snow.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/dlcv_hw4/data/synth.py tests/data/test_synth_snow.py
git commit -m "feat(synth): S1 round semi-transparent snow flakes (layer+alpha)"
```

---

## Task 4: photometric 清理（移除 `sample_ab`）

**Files:**
- Modify: `src/dlcv_hw4/data/synth.py`
- Test: `tests/data/test_synth_photometric.py`

- [ ] **Step 1: 取代測試（失敗）**

取代 `tests/data/test_synth_photometric.py` 全部內容（移除 `sample_ab` 測試，保留 `apply_photometric`）：

```python
import numpy as np
from dlcv_hw4.data.synth import apply_photometric


def test_apply_photometric_shifts_stats():
    clean = np.full((16, 16, 3), 100.0, np.float32)
    out = apply_photometric(clean, a=0.8, b=30.0)
    assert np.allclose(out, 0.8 * 100 + 30)


def test_apply_photometric_clamps():
    bright = apply_photometric(np.full((4, 4, 3), 250.0, np.float32), a=1.0, b=50.0)
    assert bright.max() <= 255.0
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `python -m pytest tests/data/test_synth_photometric.py -q`
Expected: FAIL（仍 import `sample_ab`）→ 失敗來自舊測試已被取代後若 synth 仍含 sample_ab 不影響；本步驟確保新測試在移除前後皆綠。先跑一次應 PASS（`apply_photometric` 未變）。若 PASS 視為已達標，直接到 Step 3 清理。

- [ ] **Step 3: 移除未用的 `sample_ab`**

從 `synth.py` 刪除 `sample_ab` 函式（`synthesize` 改用 per-weather 純量 a/b，見 Task 5，不再需要取樣）。`apply_photometric` 保持不變：

```python
def apply_photometric(clean, a, b):
    return np.clip(a * clean.astype(np.float32) + b, 0.0, 255.0)
```

- [ ] **Step 4: 跑測試確認通過**

Run: `python -m pytest tests/data/test_synth_photometric.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/dlcv_hw4/data/synth.py tests/data/test_synth_photometric.py
git commit -m "refactor(synth): drop unused sample_ab; photometric stays a*clean+b"
```

---

## Task 5: `synthesize` alpha-over 合成 + 新參數結構

**Files:**
- Modify: `src/dlcv_hw4/data/synth.py`
- Test: `tests/data/test_synth_compose.py`

- [ ] **Step 1: 取代測試（失敗）**

取代 `tests/data/test_synth_compose.py` 全部內容（採用新 per-weather 參數結構）：

```python
import numpy as np
from dlcv_hw4.data.synth import synthesize

STATS = {
    "rain": {"photometric": {"a": 0.85, "b": 20.0},
             "streak": {"n_dir": [1, 2], "angle_deg": 15, "density": 0.6,
                        "len_min": 40, "len_max": 120, "width": 5.0,
                        "opacity": 0.7, "brightness": 240.0,
                        "len_jitter": 0.2, "bright_jitter": 0.1}},
    "snow": {"photometric": {"a": 1.0, "b": 0.0},
             "flake": {"density": [0.004, 0.008], "radius_small": [0.8, 2.0],
                       "radius_large": [3.0, 4.0], "large_frac": 0.08,
                       "opacity": 0.5, "brightness": 245.0, "softness": 0.5}},
}


def test_synthesize_rain_outputs_image_and_mask():
    rng = np.random.default_rng(0)
    clean = rng.uniform(0, 255, (96, 96, 3)).astype(np.float32)
    degraded, mask = synthesize(clean, "rain", STATS, rng)
    assert degraded.shape == (96, 96, 3) and mask.shape == (96, 96)
    assert degraded.min() >= 0 and degraded.max() <= 255
    assert mask.max() > 0


def test_synthesize_snow_is_semi_transparent():
    """alpha-over：雪花處 degraded 介於 base 與白之間（半透明，非塗死）。"""
    rng = np.random.default_rng(2)
    clean = np.full((48, 48, 3), 60.0, np.float32)          # 深色底
    degraded, mask = synthesize(clean, "snow", STATS, rng)
    lit = mask > 1.0                                         # 有雪花處
    assert lit.any()
    vals = degraded[lit]
    assert vals.min() > 60.0          # 比底亮（有雪）
    assert vals.max() < 245.0         # 未塗到純白（半透明）


def test_synthesize_rain_photometric_lifts_dark():
    rng = np.random.default_rng(5)
    clean = np.full((32, 32, 3), 0.0, np.float32)           # 純黑底
    degraded, _ = synthesize(clean, "rain", STATS, rng)
    # a*0+b=20 → 非雨處底色被抬到約 20。雨條密集會主導 median，
    # 故用低百分位（非雨條的暗像素）檢查光度底，不受雨條覆蓋率影響。
    assert 15 < np.percentile(degraded, 5) < 35
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `python -m pytest tests/data/test_synth_compose.py -q`
Expected: FAIL（舊 `synthesize` 用純加法 + 舊 stats 結構）

- [ ] **Step 3: 取代 `synthesize`**

```python
def synthesize(clean, weather, stats, rng):
    """回傳 (degraded(H,W,3) 0-255, mask(H,W))。

    base = a*clean+b（光度層）；render 回傳 (layer 近白, alpha)；
    degraded = (1-alpha)*base + alpha*layer（alpha-over 半透明）；mask = alpha*layer。
    """
    s = stats[weather]
    pm = s["photometric"]
    base = apply_photometric(clean, pm["a"], pm["b"])
    h, w = clean.shape[:2]
    if weather == "rain":
        layer, alpha = render_rain(rng, h, w, s["streak"])
    else:
        layer, alpha = render_snow(rng, h, w, s["flake"])
    a3 = alpha[..., None]
    lay3 = layer[..., None]
    degraded = np.clip((1.0 - a3) * base + a3 * lay3, 0.0, 255.0).astype(np.float32)
    mask = (alpha * layer).astype(np.float32)
    return degraded, mask
```

- [ ] **Step 4: 跑測試確認通過**

Run: `python -m pytest tests/data/test_synth_compose.py -q`
Expected: PASS

- [ ] **Step 5: 更新 `test_dataset.py` 的 STATS 為新結構**

`tests/data/test_dataset.py` 第 7–13 行的 `STATS` 用舊結構，其 `test_synthetic_branch_gives_full_map_weight`（`p_synth=1.0`）會呼叫 `synthesize` 而失敗。取代第 7–13 行為：

```python
STATS = {
    "rain": {"photometric": {"a": 0.85, "b": 20.0},
             "streak": {"n_dir": [1, 2], "angle_deg": 15, "density": 0.6,
                        "len_min": 40, "len_max": 120, "width": 5.0,
                        "opacity": 0.7, "brightness": 240.0,
                        "len_jitter": 0.2, "bright_jitter": 0.1}},
    "snow": {"photometric": {"a": 1.0, "b": 8.0},
             "flake": {"density": [0.004, 0.008], "radius_small": [0.8, 2.0],
                       "radius_large": [3.0, 4.0], "large_frac": 0.08,
                       "opacity": 0.5, "brightness": 245.0, "softness": 0.5}},
}
```

- [ ] **Step 5b: 遷移 `dataset.py` 讀取新 photometric 結構**

`src/dlcv_hw4/data/dataset.py` 也直接讀舊 stats（不只 `synthesize`）。第 83 行與第 88-89 行用 `self.stats[w]["a"][0]` / `["b"][0]`（舊頂層 list）。改為讀新的 per-weather `photometric` 純量，與 `synthesize` 同一真相來源：

第 83 行：
```python
            a, b = self.stats[weather_str]["photometric"]["a"], self.stats[weather_str]["photometric"]["b"]
```
第 88-89 行：
```python
        photo_target = (self.stats[final_weather]["photometric"]["a"],
                        self.stats[final_weather]["photometric"]["b"] / 255.0)
```
（去掉 `[0]` list 索引，因新值為純量。語意：deg_map 估計與光度頭監督目標都改用合成所用的 photometric，B 調參後即反映真實光度。）

- [ ] **Step 6: 全資料層測試**

Run: `python -m pytest tests/data/ -q`
Expected: PASS（含 `test_dataset.py` 真實分支 p_synth=0 走第 83/88 行新結構、及 p_synth=1.0 走 `synthesize`）

- [ ] **Step 7: Commit**

```bash
git add src/dlcv_hw4/data/synth.py src/dlcv_hw4/data/dataset.py tests/data/test_synth_compose.py tests/data/test_dataset.py
git commit -m "feat(synth): alpha-over compositing + per-weather param structure"
```

---

## Task 6: 擴充 `degradation_stats.json` 初值（資料驅動 A）

**Files:**
- Modify: `degradation_stats.json`

- [ ] **Step 1: 在 rain/snow 下新增子欄位**

保留既有頂層 `a`/`b` 統計（參考），新增以下子欄位（初值依鑑識量測 + 使用者直覺：雨抬亮輕、雨條長密 width≈5 opacity 中高；雪輕、小圓半透明）：

```json
{
  "rain": {
    "a": [0.8447, 0.1317],
    "b": [73.32, 32.35],
    "photometric": {"a": 0.85, "b": 20.0},
    "streak": {"n_dir": [1, 2], "angle_deg": 15, "density": 0.6,
               "len_min": 40, "len_max": 120, "width": 5.0,
               "opacity": 0.7, "brightness": 240.0,
               "len_jitter": 0.2, "bright_jitter": 0.1}
  },
  "snow": {
    "a": [0.8910, 0.0790],
    "b": [25.64, 18.57],
    "photometric": {"a": 1.0, "b": 8.0},
    "flake": {"density": [0.004, 0.008], "radius_small": [0.8, 2.0],
              "radius_large": [3.0, 4.0], "large_frac": 0.08,
              "opacity": 0.5, "brightness": 245.0, "softness": 0.5}
  }
}
```

（保留各天氣原有的 `streak`/`flake` 舊鍵會與新鍵衝突——直接以上述新結構覆寫該兩鍵內容。）

- [ ] **Step 2: 驗證可載入且 synthesize 正常**

Run:
```bash
python -c "import json,numpy as np; from dlcv_hw4.data.synth import synthesize; \
s=json.load(open('degradation_stats.json')); c=np.full((128,128,3),120.0,np.float32); \
import numpy; d,m=synthesize(c,'rain',s,numpy.random.default_rng(0)); \
print('rain',d.shape,round(float(d.mean()),1),'mask',round(float(m.max()),1)); \
d,m=synthesize(c,'snow',s,numpy.random.default_rng(0)); \
print('snow',d.shape,round(float(d.mean()),1),'mask',round(float(m.max()),1))"
```
Expected: 兩行輸出，shape (128,128,3)，無例外。

- [ ] **Step 3: Commit**

```bash
git add degradation_stats.json
git commit -m "feat(synth): extend degradation_stats.json with streak/flake/photometric params"
```

---

## Task 7: 調參工具 `tune_synth.py`（B 階段引擎）

**Files:**
- Create: `src/dlcv_hw4/scripts/tune_synth.py`

- [ ] **Step 1: 建立工具**

```python
"""B 階段調參引擎：在指定 clean 圖上合成，與真實 degraded 並排存 PNG。

用法：
  python -m dlcv_hw4.scripts.tune_synth --weather rain --idx 1 50 150 \
      --stats degradation_stats.json --out results/tune_rain.png
"""
import argparse
import json
import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..data.synth import synthesize

_CLEAN = "data/train/clean"
_DEG = "data/train/degraded"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weather", choices=["rain", "snow"], required=True)
    ap.add_argument("--idx", nargs="+", default=["1", "50", "150"])
    ap.add_argument("--stats", default="degradation_stats.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    stats = json.load(open(args.stats))
    rng = np.random.default_rng(args.seed)
    out = args.out or f"results/tune_{args.weather}.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)

    n = len(args.idx)
    fig, ax = plt.subplots(n, 3, figsize=(13, 4.3 * n))
    if n == 1:
        ax = ax[None, :]
    cols = ["clean", f"REAL {args.weather}", "OUR synth"]
    for r, idx in enumerate(args.idx):
        cc = np.asarray(Image.open(f"{_CLEAN}/{args.weather}_clean-{idx}.png").convert("RGB"), np.float32)
        real = np.asarray(Image.open(f"{_DEG}/{args.weather}-{idx}.png").convert("RGB"))
        synth, _ = synthesize(cc, args.weather, stats, rng)
        for c, im in enumerate([cc / 255, real / 255, np.clip(synth, 0, 255) / 255]):
            ax[r, c].imshow(im)
            ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title(cols[c], fontsize=14)
    plt.tight_layout()
    plt.savefig(out, dpi=88, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 執行產出對照圖（雨、雪各一）**

Run:
```bash
python -m dlcv_hw4.scripts.tune_synth --weather rain --idx 1 50 150 2>/dev/null
python -m dlcv_hw4.scripts.tune_synth --weather snow --idx 1 50 150 2>/dev/null
```
Expected: 印出 `wrote results/tune_rain.png` 與 `wrote results/tune_snow.png`，檔案存在。

- [ ] **Step 3: Commit**

```bash
git add src/dlcv_hw4/scripts/tune_synth.py
git commit -m "feat(synth): tune_synth.py real-vs-synth side-by-side harness"
```

---

## Task 8: 目視迭代調參（B 階段，互動，非自動化）

**Files:**
- Modify: `degradation_stats.json`（反覆調參數）

> 此任務為人在迴圈的互動調參，不是自動化步驟、無單元測試。執行者與使用者一起進行。

- [ ] **Step 1:** 跑 `tune_synth.py` 產雨/雪對照，貼給使用者。
- [ ] **Step 2:** 依使用者回饋（更密/更細/更長/更透/降 b 等）修改 `degradation_stats.json` 對應參數。
- [ ] **Step 3:** 重跑 `tune_synth.py`，換 idx 驗證泛化，重複到使用者滿意。
- [ ] **Step 4:** 最終跑多張（含未調過的 idx）`real_vs_synth_{rain,snow}` 對照確認泛化。
- [ ] **Step 5:** Commit 收斂後的參數：

```bash
git add degradation_stats.json
git commit -m "tune(synth): converged rain/snow synthesis params (visual match)"
```

---

## Self-Review 註記

- **Spec 涵蓋**：alpha-over（T5）、R1 雨條（T1/T2）、S1 雪花（T3）、photometric per-weather 可調（T4/T5/T6）、參數擴充 degradation_stats.json（T6）、tune_synth.py（T7）、A 初值 + B 迭代（T6/T8）、介面不變（T5 Step5 驗 dataset）。`calibrate.py` 背景重擬合為 spec 選做項，未排入任務（初值改以鑑識量測 + 目視取代，符合「純統計不足」結論）；若 B 階段發現 a/b 需係統重算再回補。
- **型別一致**：`render_rain`/`render_snow` 皆回傳 `(layer, alpha)`；`synthesize` 以 `(1-α)·base+α·layer` 組裝、`mask=α·layer`；`_add_streak`/`_add_flake` 就地改 alpha。各 Task 的 STATS 結構一致（photometric/streak/flake）。
- **非目標**：不重訓、不改模型/光度頭（與 spec 一致）。
