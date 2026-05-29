# PromptIR 雨/雪影像還原 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `src/` 從頭重寫並改良 PromptIR，訓練單一盲模型同時還原雨/雪退化影像，超越 PSNR 33.01，並產出 `pred.npz`。

**Architecture:** 4 層 UNet（Transformer blocks `[4,6,6,8]` + 3 個 prompt block）為主幹，疊加頻率感知 block、全域光度校正 head、prompt 雨雪輔助分類、退化圖預測輔助頭；資料端以校正式跨天氣物理合成增強，訓練採漸進解析度 + 兩階段（多損失→純 Charbonnier）+ DDP/AMP/EMA，推論用翻轉 TTA 與 ensemble。

**Tech Stack:** Python 3.10–3.12、PyTorch（cu128）、einops、PyYAML、pytorch-msssim、pytest、uv（套件管理）。

---

## 設計依據（來自 spec）

`docs/superpowers/specs/2026-05-29-promptir-rain-snow-restoration-design.md`。關鍵事實：

- Rain：1600 退化 / 300 不重複乾淨場景（每場景相隔 300 的索引共用乾淨圖）；Snow：1600/1600 全獨立；Rain∩Snow 乾淨圖 = 0。
- 退化 ≈ `a·clean + b`（全域光度）+ 加性層；Rain a≈0.84/b≈73、Snow a≈0.89/b≈27。
- 每張圖單一天氣；單張雨圖內雨空間大致均勻、雨角 ≤15°、1–3 方向。
- 影像皆 256×256 RGB；test 為 `0.png…99.png` 無標籤。

---

## 共用介面契約（跨任務一致，請勿更名）

**Dataset item**（`dict`）：
- `degraded`: `FloatTensor (3,H,W)`，值域 `[0,1]`
- `clean`: `FloatTensor (3,H,W)`，值域 `[0,1]`
- `weather`: `int`，`0=rain, 1=snow`
- `deg_map`: `FloatTensor (1,H,W)`，值域 `[0,1]`（加性退化層亮度，標準化後）
- `map_weight`: `float`，合成樣本 = 1.0、真實配對 = `cfg.real_map_weight`

**Model forward**：`model(degraded) -> dict`
- `out`: `(B,3,H,W)`，還原結果，值域 `[0,1]`（最後 sigmoid 或 clamp）
- `cls_logits`: `(B,2)`，雨/雪分類 logits
- `deg_map`: `(B,1,H,W)`，預測退化圖
- `photo_ab`: `(B,3,2)`，per-channel 預測 `(a,b)`（僅供分析/可選監督）

**Loss**：`criterion(output: dict, batch: dict, stage: int) -> (total: Tensor, terms: dict[str,float])`

**Config**：YAML → `dict`，CLI 以 `--set key=value`（點分路徑）覆寫。

**PSNR**：`psnr(pred, gt, max_val=1.0) -> float`（batch 平均）。

**Calibration JSON** (`degradation_stats.json`)：
```json
{"rain": {"a": [mean,std], "b": [mean,std], "streak": {"density":[lo,hi], "length":[lo,hi], "angle_deg":[lo,hi], "n_dir":[1,3], "intensity":[lo,hi]}},
 "snow": {"a": [mean,std], "b": [mean,std], "flake": {"density":[lo,hi], "radius":[lo,hi], "intensity":[lo,hi]}}}
```

---

## 檔案結構

```
src/dlcv_hw4/
  __init__.py
  data/
    __init__.py
    split.py          # 場景級切分
    calibrate.py      # 退化參數估計
    synth.py          # 光度層 + 雨/雪渲染 + 合成
    dataset.py        # PairedRestorationDataset
  models/
    __init__.py
    layers.py         # LayerNorm、MDTA、GDFN、TransformerBlock、下/上採樣
    frequency.py      # FrequencyBlock（③）
    prompt.py         # PGM、PIM、PromptBlock + 分類頭
    photometric.py    # PhotometricHead（④）
    degmap.py         # DegradationMapHead + soft gate
    promptir.py       # PromptIR 主體
  losses/
    __init__.py
    losses.py         # Charbonnier/FFT/Edge/MSSSIM/CE/DegMap + CombinedLoss
  engine/
    __init__.py
    config.py         # YAML 載入 + CLI 覆寫 + run dir
    metrics.py        # psnr
    train.py          # 訓練迴圈（DDP/AMP/EMA/warmup-cosine/漸進/兩階段）
    validate.py       # 驗證 + 分類預測收集
    inference.py      # TTA + ensemble
    visualize.py      # training curve / confusion matrix / 還原樣例
  scripts/
    __init__.py
    calibrate_degradation.py
    train.py
    predict_npz.py
    visualize.py
configs/
  default.yaml
tests/
  ...（對應各模組）
```

外掛 `pyproject.toml` 加入 `einops`、`pyyaml`、`tqdm`、`pytorch-msssim`；dev 群組加 `pytest`。測試一律 `uv run pytest`。

---

## Phase 0 — 專案骨架

### Task 1: 套件骨架與依賴

**Files:**
- Create: `src/dlcv_hw4/__init__.py`（內容：`__version__ = "0.1.0"`）
- Create: `src/dlcv_hw4/data/__init__.py`、`src/dlcv_hw4/models/__init__.py`、`src/dlcv_hw4/losses/__init__.py`、`src/dlcv_hw4/engine/__init__.py`、`src/dlcv_hw4/scripts/__init__.py`（皆空檔）
- Create: `tests/__init__.py`（空檔）
- Modify: `pyproject.toml`、`.gitignore`
- Test: `tests/test_smoke.py`

- [ ] **Step 1: 加入依賴**

Run:
```bash
uv add einops pyyaml tqdm pytorch-msssim
uv add --group dev pytest
```

- [ ] **Step 2: 在 pyproject.toml 設定套件路徑**

於 `pyproject.toml` 末尾加入（讓 `src/` layout 可被匯入）：
```toml
[tool.hatch.build.targets.wheel]
packages = ["src/dlcv_hw4"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
```
（若 build backend 非 hatchling，改用對應設定；`pythonpath=["src"]` 是測試能 import 的關鍵。）

- [ ] **Step 3: 更新 .gitignore**

在檔案末 `### project ###` 區塊 `/data` 下新增：
```
/results
*.ckpt
*.pth
*.npz
degradation_stats.json
```

- [ ] **Step 4: 寫煙霧測試**

`tests/test_smoke.py`：
```python
def test_package_imports():
    import dlcv_hw4
    assert dlcv_hw4.__version__ == "0.1.0"
```

- [ ] **Step 5: 執行測試確認通過**

Run: `uv run pytest tests/test_smoke.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add -A && git commit -m "chore: scaffold src package, deps, gitignore"
```

---

## Phase 1 — 場景級切分與退化校正

### Task 2: 場景級 train/val 切分（防洩漏）

**Files:**
- Create: `src/dlcv_hw4/data/split.py`
- Test: `tests/data/test_split.py`（先建 `tests/data/__init__.py`）

依據：rain 同一乾淨場景的多個變體必須整組同屬 train 或 val；snow 每張獨立。以乾淨圖 md5 分組。

- [ ] **Step 1: 寫失敗測試**

`tests/data/test_split.py`：
```python
import numpy as np
from PIL import Image
from dlcv_hw4.data.split import group_by_scene, scene_level_split


def _make_img(path, val):
    Image.fromarray(np.full((8, 8, 3), val, np.uint8)).save(path)


def test_group_by_scene_groups_identical_cleans(tmp_path):
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    # 兩個場景，各兩個變體（相同乾淨圖內容）
    _make_img(clean_dir / "rain_clean-1.png", 10)
    _make_img(clean_dir / "rain_clean-2.png", 20)
    _make_img(clean_dir / "rain_clean-3.png", 10)  # 同場景 1
    _make_img(clean_dir / "rain_clean-4.png", 20)  # 同場景 2
    groups = group_by_scene(str(clean_dir), prefix="rain_clean")
    assert len(groups) == 2
    assert all(len(v) == 2 for v in groups.values())


def test_split_no_scene_leakage(tmp_path):
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    for i in range(1, 11):
        _make_img(clean_dir / f"rain_clean-{i}.png", (i - 1) % 5)  # 5 場景×2
    groups = group_by_scene(str(clean_dir), prefix="rain_clean")
    train, val = scene_level_split(groups, val_ratio=0.4, seed=0)
    train_scenes = {s for s, _ in train}
    val_scenes = {s for s, _ in val}
    assert train_scenes.isdisjoint(val_scenes)
    # val 場景數約 40%
    assert len(val_scenes) == 2
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/data/test_split.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 實作**

`src/dlcv_hw4/data/split.py`：
```python
"""場景級資料切分：同一乾淨場景的所有變體不得跨 train/val。"""
import hashlib
import os
import random
from collections import defaultdict


def _img_hash(path):
    from PIL import Image
    import numpy as np
    arr = np.asarray(Image.open(path).convert("RGB"))
    return hashlib.md5(arr.tobytes()).hexdigest()


def group_by_scene(clean_dir, prefix):
    """回傳 {scene_hash: [檔名,...]}，依乾淨圖內容分組。"""
    groups = defaultdict(list)
    for fn in sorted(os.listdir(clean_dir)):
        if fn.startswith(prefix) and fn.lower().endswith((".png", ".jpg", ".jpeg")):
            groups[_img_hash(os.path.join(clean_dir, fn))].append(fn)
    return dict(groups)


def scene_level_split(groups, val_ratio, seed):
    """回傳 (train, val)，元素為 (scene_hash, [檔名,...])。整組分配，無洩漏。"""
    scenes = sorted(groups.items())
    rng = random.Random(seed)
    rng.shuffle(scenes)
    n_val = max(1, round(len(scenes) * val_ratio))
    return scenes[n_val:], scenes[:n_val]
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/data/test_split.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat(data): scene-level split to prevent rain-variant leakage"
```

---

### Task 3: 退化校正（估計 a,b 與加性層統計）

**Files:**
- Create: `src/dlcv_hw4/data/calibrate.py`
- Test: `tests/data/test_calibrate.py`

- [ ] **Step 1: 寫失敗測試**

`tests/data/test_calibrate.py`：
```python
import numpy as np
from dlcv_hw4.data.calibrate import fit_affine, summarize_pairs


def test_fit_affine_recovers_known_params():
    rng = np.random.default_rng(0)
    clean = rng.uniform(0, 255, (64, 64, 3)).astype(np.float32)
    degraded = np.clip(0.8 * clean + 30.0, 0, 255)
    a, b = fit_affine(clean, degraded)
    assert abs(a - 0.8) < 0.02
    assert abs(b - 30.0) < 2.0


def test_summarize_collects_distribution():
    rng = np.random.default_rng(1)
    pairs = []
    for _ in range(5):
        clean = rng.uniform(0, 255, (32, 32, 3)).astype(np.float32)
        degraded = np.clip(0.85 * clean + 25.0, 0, 255)
        pairs.append((clean, degraded))
    stats = summarize_pairs(pairs)
    assert abs(stats["a"][0] - 0.85) < 0.03
    assert abs(stats["b"][0] - 25.0) < 3.0
    assert "additive_pos_frac" in stats
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/data/test_calibrate.py -v`
Expected: FAIL

- [ ] **Step 3: 實作**

`src/dlcv_hw4/data/calibrate.py`：
```python
"""估計退化的全域光度仿射 (a,b) 與加性層統計，輸出 degradation_stats.json。"""
import numpy as np


def fit_affine(clean, degraded):
    """穩健最小平方擬合 degraded ≈ a*clean + b（全通道一起）。回傳 (a, b)。"""
    x = clean.reshape(-1).astype(np.float64)
    y = degraded.reshape(-1).astype(np.float64)
    a, b = np.polyfit(x, y, 1)
    return float(a), float(b)


def summarize_pairs(pairs):
    """pairs: [(clean(H,W,3), degraded(H,W,3)), ...] 值域 0-255。"""
    a_list, b_list, pos_frac = [], [], []
    for clean, degraded in pairs:
        a, b = fit_affine(clean, degraded)
        a_list.append(a)
        b_list.append(b)
        resid = degraded - (a * clean + b)
        pos_frac.append(float((resid > 30).mean()))
    return {
        "a": [float(np.mean(a_list)), float(np.std(a_list))],
        "b": [float(np.mean(b_list)), float(np.std(b_list))],
        "additive_pos_frac": [float(np.mean(pos_frac)), float(np.std(pos_frac))],
    }
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/data/test_calibrate.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat(data): degradation calibration (affine fit + stats)"
```

---

## Phase 2 — 退化合成器

### Task 4: 光度層取樣

**Files:**
- Create: `src/dlcv_hw4/data/synth.py`
- Test: `tests/data/test_synth_photometric.py`

- [ ] **Step 1: 寫失敗測試**

`tests/data/test_synth_photometric.py`：
```python
import numpy as np
from dlcv_hw4.data.synth import apply_photometric, sample_ab


def test_sample_ab_within_range():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b = sample_ab(rng, a_mean=0.84, a_std=0.14, b_mean=73, b_std=34)
        assert 0.4 <= a <= 1.2
        assert 0 <= b <= 200


def test_apply_photometric_shifts_stats():
    clean = np.full((16, 16, 3), 100.0, np.float32)
    out = apply_photometric(clean, a=0.8, b=30.0)
    assert np.allclose(out, 0.8 * 100 + 30)
    # clamp 邊界
    bright = apply_photometric(np.full((4, 4, 3), 250.0, np.float32), a=1.0, b=50)
    assert bright.max() <= 255.0
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/data/test_synth_photometric.py -v`
Expected: FAIL

- [ ] **Step 3: 實作（建立 synth.py 起手）**

`src/dlcv_hw4/data/synth.py`：
```python
"""校正式退化合成：光度層 + 雨條/雪花加性層。輸入/輸出皆 0-255 float32 (H,W,3)。"""
import numpy as np


def sample_ab(rng, a_mean, a_std, b_mean, b_std):
    """從常態取樣 (a,b) 並截到合理範圍。"""
    a = float(np.clip(rng.normal(a_mean, a_std), 0.4, 1.2))
    b = float(np.clip(rng.normal(b_mean, b_std), 0.0, 200.0))
    return a, b


def apply_photometric(clean, a, b):
    return np.clip(a * clean.astype(np.float32) + b, 0.0, 255.0)
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/data/test_synth_photometric.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat(synth): photometric layer sampling"
```

---

### Task 5: 雨條渲染

**Files:**
- Modify: `src/dlcv_hw4/data/synth.py`
- Test: `tests/data/test_synth_rain.py`

依據：角度 ≤15°（離垂直）、1–3 方向、全圖均勻、長度/密度/強度由參數控制。

- [ ] **Step 1: 寫失敗測試**

`tests/data/test_synth_rain.py`：
```python
import numpy as np
from dlcv_hw4.data.synth import render_rain_layer


def test_rain_layer_shape_and_nonneg():
    rng = np.random.default_rng(0)
    layer = render_rain_layer(rng, h=64, w=64, density=0.05,
                              length=12, angle_deg=10, intensity=180)
    assert layer.shape == (64, 64)
    assert layer.min() >= 0
    assert layer.max() <= 255
    assert layer.mean() > 0  # 有雨


def test_rain_angle_near_vertical():
    rng = np.random.default_rng(1)
    # 角度限制：呼叫端應只傳 <=15；此處驗證 0 度時條紋為縱向
    layer = render_rain_layer(rng, h=64, w=64, density=0.1,
                              length=20, angle_deg=0, intensity=200)
    col_energy = layer.sum(axis=0)  # 縱向累積
    row_energy = layer.sum(axis=1)
    # 縱向條紋 → 列方向變異大於行方向（條紋細長）
    assert col_energy.std() > row_energy.std() * 0.5
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/data/test_synth_rain.py -v`
Expected: FAIL

- [ ] **Step 3: 實作**

於 `src/dlcv_hw4/data/synth.py` 追加：
```python
def render_rain_layer(rng, h, w, density, length, angle_deg, intensity):
    """產生單一方向的雨條亮度層 (H,W) 0-255。用稀疏點 + 方向性運動模糊。"""
    n = max(1, int(density * h * w / max(length, 1)))
    seeds = np.zeros((h, w), np.float32)
    ys = rng.integers(0, h, size=n)
    xs = rng.integers(0, w, size=n)
    seeds[ys, xs] = rng.uniform(0.6, 1.0, size=n) * intensity
    # 沿角度方向做運動模糊（角度離垂直 angle_deg）
    theta = np.deg2rad(angle_deg)
    dx, dy = np.sin(theta), np.cos(theta)
    layer = np.zeros_like(seeds)
    for t in range(length):
        shift_y = int(round(dy * t))
        shift_x = int(round(dx * t))
        layer += np.roll(np.roll(seeds, shift_y, axis=0), shift_x, axis=1) * (1 - t / length)
    return np.clip(layer, 0, 255)


def render_rain(rng, h, w, params):
    """合成 1–3 方向雨條，回傳 (H,W) 亮度層。params: dict of ranges。"""
    n_dir = int(rng.integers(params["n_dir"][0], params["n_dir"][1] + 1))
    total = np.zeros((h, w), np.float32)
    for _ in range(n_dir):
        angle = float(rng.uniform(-params["angle_deg"][1], params["angle_deg"][1]))
        angle = float(np.clip(angle, -15, 15))  # 物理先驗：離垂直 <=15
        total = np.maximum(total, render_rain_layer(
            rng, h, w,
            density=rng.uniform(*params["density"]),
            length=int(rng.uniform(*params["length"])),
            angle_deg=angle,
            intensity=rng.uniform(*params["intensity"]),
        ))
    return total
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/data/test_synth_rain.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat(synth): directional rain streak renderer (<=15deg, 1-3 dirs)"
```

---

### Task 6: 雪花渲染

**Files:**
- Modify: `src/dlcv_hw4/data/synth.py`
- Test: `tests/data/test_synth_snow.py`

- [ ] **Step 1: 寫失敗測試**

`tests/data/test_synth_snow.py`：
```python
import numpy as np
from dlcv_hw4.data.synth import render_snow


def test_snow_is_sparse_bright():
    rng = np.random.default_rng(0)
    params = {"density": [0.01, 0.02], "radius": [1, 2], "intensity": [200, 255]}
    layer = render_snow(rng, h=64, w=64, params=params)
    assert layer.shape == (64, 64)
    # 稀疏：高亮像素佔比低
    assert (layer > 100).mean() < 0.2
    assert layer.max() > 150  # 有明亮雪點
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/data/test_synth_snow.py -v`
Expected: FAIL

- [ ] **Step 3: 實作**

於 `synth.py` 追加：
```python
def render_snow(rng, h, w, params):
    """稀疏白色雪點亮度層 (H,W) 0-255。"""
    layer = np.zeros((h, w), np.float32)
    n = int(rng.uniform(*params["density"]) * h * w)
    ys = rng.integers(0, h, size=n)
    xs = rng.integers(0, w, size=n)
    vals = rng.uniform(*params["intensity"], size=n)
    for y, x, v in zip(ys, xs, vals):
        r = int(rng.uniform(*params["radius"]))
        y0, y1 = max(0, y - r), min(h, y + r + 1)
        x0, x1 = max(0, x - r), min(w, x + r + 1)
        layer[y0:y1, x0:x1] = np.maximum(layer[y0:y1, x0:x1], v)
    return np.clip(layer, 0, 255)
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/data/test_synth_snow.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat(synth): sparse snow flake renderer"
```

---

### Task 7: 合成組裝 + 精確 mask

**Files:**
- Modify: `src/dlcv_hw4/data/synth.py`
- Test: `tests/data/test_synth_compose.py`

- [ ] **Step 1: 寫失敗測試**

`tests/data/test_synth_compose.py`：
```python
import numpy as np
from dlcv_hw4.data.synth import synthesize

STATS = {
    "rain": {"a": [0.84, 0.14], "b": [73, 34],
             "streak": {"density": [0.03, 0.08], "length": [8, 20],
                        "angle_deg": [0, 15], "n_dir": [1, 3], "intensity": [120, 200]}},
    "snow": {"a": [0.89, 0.07], "b": [27, 18],
             "flake": {"density": [0.01, 0.03], "radius": [1, 2], "intensity": [200, 255]}},
}


def test_synthesize_rain_outputs_image_and_mask():
    rng = np.random.default_rng(0)
    clean = rng.uniform(0, 255, (64, 64, 3)).astype(np.float32)
    degraded, mask = synthesize(clean, weather="rain", stats=STATS, rng=rng)
    assert degraded.shape == (64, 64, 3)
    assert mask.shape == (64, 64)
    assert degraded.min() >= 0 and degraded.max() <= 255
    assert mask.max() > 0  # 有退化


def test_synthesize_snow_brighter_than_clean():
    rng = np.random.default_rng(2)
    clean = np.full((32, 32, 3), 100.0, np.float32)
    degraded, _ = synthesize(clean, weather="snow", stats=STATS, rng=rng)
    assert degraded.mean() > clean.mean()  # b>0 提亮
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/data/test_synth_compose.py -v`
Expected: FAIL

- [ ] **Step 3: 實作**

於 `synth.py` 追加：
```python
def synthesize(clean, weather, stats, rng):
    """回傳 (degraded(H,W,3) 0-255, mask(H,W) 0-255)。mask = 加性層亮度。"""
    s = stats[weather]
    a, b = sample_ab(rng, s["a"][0], s["a"][1], s["b"][0], s["b"][1])
    base = apply_photometric(clean, a, b)
    h, w = clean.shape[:2]
    if weather == "rain":
        layer = render_rain(rng, h, w, s["streak"])
    else:
        layer = render_snow(rng, h, w, s["flake"])
    degraded = np.clip(base + layer[..., None], 0.0, 255.0)
    return degraded, layer
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/data/test_synth_compose.py -v`
Expected: PASS

- [ ] **Step 5: 寫合成 vs 真實一致性驗證腳本**

`src/dlcv_hw4/scripts/calibrate_degradation.py`：
```python
"""掃描真實配對輸出 degradation_stats.json，並比對合成 vs 真實統計、存圖。"""
import argparse
import json
import os
import numpy as np
from PIL import Image

from dlcv_hw4.data.calibrate import summarize_pairs


def _load(path):
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32)


def _collect(degraded_dir, clean_dir, deg_prefix, clean_prefix, limit):
    pairs = []
    for i in range(1, limit + 1):
        d = os.path.join(degraded_dir, f"{deg_prefix}-{i}.png")
        c = os.path.join(clean_dir, f"{clean_prefix}-{i}.png")
        if os.path.exists(d) and os.path.exists(c):
            pairs.append((_load(c), _load(d)))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/train")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--out", default="degradation_stats.json")
    args = ap.parse_args()

    deg = os.path.join(args.data_root, "degraded")
    cln = os.path.join(args.data_root, "clean")
    rain = summarize_pairs(_collect(deg, cln, "rain", "rain_clean", args.limit))
    snow = summarize_pairs(_collect(deg, cln, "snow", "snow_clean", args.limit))

    # 加性層的渲染參數採 spec 的合理預設（密度/長度由 additive_pos_frac 校準）
    stats = {
        "rain": {"a": rain["a"], "b": rain["b"],
                 "streak": {"density": [0.03, 0.08], "length": [8, 20],
                            "angle_deg": [0, 15], "n_dir": [1, 3], "intensity": [120, 200]}},
        "snow": {"a": snow["a"], "b": snow["b"],
                 "flake": {"density": [0.01, 0.03], "radius": [1, 2], "intensity": [200, 255]}},
    }
    with open(args.out, "w") as f:
        json.dump(stats, f, indent=2)
    print("rain pos_frac (real):", rain["additive_pos_frac"])
    print("snow pos_frac (real):", snow["additive_pos_frac"])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: 產生統計並 sanity check**

Run: `uv run python -m dlcv_hw4.scripts.calibrate_degradation --limit 200`
Expected: 印出 rain pos_frac ≈ 0.6、snow pos_frac ≈ 0.13，產生 `degradation_stats.json`。
> 若合成 `synthesize` 的 `(mask>30)` 比例與真實 pos_frac 差太多，調整 streak/flake 的 density 範圍重跑（report 用此比對圖佐證一致性）。

- [ ] **Step 7: Commit**

```bash
git add -A && git commit -m "feat(synth): compose degraded+mask & calibration script"
```

---

## Phase 3 — Dataset

### Task 8: PairedRestorationDataset（真實/合成混合 + 幾何增強）

**Files:**
- Create: `src/dlcv_hw4/data/dataset.py`
- Test: `tests/data/test_dataset.py`

- [ ] **Step 1: 寫失敗測試**

`tests/data/test_dataset.py`：
```python
import json
import numpy as np
import torch
from PIL import Image
from dlcv_hw4.data.dataset import PairedRestorationDataset

STATS = {
    "rain": {"a": [0.84, 0.14], "b": [73, 34],
             "streak": {"density": [0.03, 0.08], "length": [8, 20],
                        "angle_deg": [0, 15], "n_dir": [1, 3], "intensity": [120, 200]}},
    "snow": {"a": [0.89, 0.07], "b": [27, 18],
             "flake": {"density": [0.01, 0.03], "radius": [1, 2], "intensity": [200, 255]}},
}


def _setup(tmp_path):
    d = tmp_path / "degraded"; c = tmp_path / "clean"
    d.mkdir(); c.mkdir()
    rng = np.random.default_rng(0)
    for i in range(1, 4):
        img = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
        Image.fromarray(img).save(c / f"rain_clean-{i}.png")
        Image.fromarray(img).save(d / f"rain-{i}.png")
        snow = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
        Image.fromarray(snow).save(c / f"snow_clean-{i}.png")
        Image.fromarray(snow).save(d / f"snow-{i}.png")
    sp = tmp_path / "stats.json"; sp.write_text(json.dumps(STATS))
    return str(d), str(c), str(sp)


def test_item_keys_and_shapes(tmp_path):
    dd, cd, sp = _setup(tmp_path)
    samples = [("rain", f"rain-{i}.png", f"rain_clean-{i}.png", 0) for i in range(1, 4)]
    ds = PairedRestorationDataset(dd, cd, samples, sp, patch=16, p_synth=0.0, train=True)
    item = ds[0]
    assert set(item) >= {"degraded", "clean", "weather", "deg_map", "map_weight"}
    assert item["degraded"].shape == (3, 16, 16)
    assert item["clean"].shape == (3, 16, 16)
    assert item["deg_map"].shape == (1, 16, 16)
    assert 0.0 <= item["degraded"].min() and item["degraded"].max() <= 1.0


def test_synthetic_branch_gives_full_map_weight(tmp_path):
    dd, cd, sp = _setup(tmp_path)
    samples = [("rain", f"rain-{i}.png", f"rain_clean-{i}.png", 0) for i in range(1, 4)]
    ds = PairedRestorationDataset(dd, cd, samples, sp, patch=16, p_synth=1.0, train=True)
    item = ds[0]
    assert item["map_weight"] == 1.0
    assert item["weather"] in (0, 1)
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/data/test_dataset.py -v`
Expected: FAIL

- [ ] **Step 3: 實作**

`src/dlcv_hw4/data/dataset.py`：
```python
"""成對還原資料集：真實配對 vs 線上合成混合，含翻轉裁切增強。"""
import json
import os
import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .synth import synthesize

_WEATHER = {"rain": 0, "snow": 1}


def _load(path):
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32)


class PairedRestorationDataset(Dataset):
    """samples: [(weather_str, degraded_fn, clean_fn, weather_id), ...]"""

    def __init__(self, degraded_dir, clean_dir, samples, stats_path,
                 patch=128, p_synth=0.5, real_map_weight=0.5,
                 cross_weather=True, train=True, seed=0):
        self.dd, self.cd = degraded_dir, clean_dir
        self.samples = samples
        self.patch = patch
        self.p_synth = p_synth
        self.real_map_weight = real_map_weight
        self.cross_weather = cross_weather
        self.train = train
        with open(stats_path) as f:
            self.stats = json.load(f)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.samples)

    def _crop(self, *imgs):
        h, w = imgs[0].shape[:2]
        p = self.patch
        if h <= p or w <= p:
            imgs = [np.array(Image.fromarray(im.astype(np.uint8)).resize((p, p)),
                             dtype=np.float32) for im in imgs]
            return imgs
        if self.train:
            y = self.rng.integers(0, h - p + 1)
            x = self.rng.integers(0, w - p + 1)
        else:
            y = (h - p) // 2
            x = (w - p) // 2
        return [im[y:y + p, x:x + p] for im in imgs]

    def _flip(self, imgs):
        if self.train and self.rng.random() < 0.5:
            imgs = [im[:, ::-1].copy() for im in imgs]
        if self.train and self.rng.random() < 0.5:
            imgs = [im[::-1, :].copy() for im in imgs]
        return imgs  # 僅水平/垂直翻轉，無 90 度旋轉（保雨向）

    def __getitem__(self, idx):
        weather_str, deg_fn, clean_fn, wid = self.samples[idx]
        clean = _load(os.path.join(self.cd, clean_fn))
        use_synth = self.train and self.rng.random() < self.p_synth
        if use_synth:
            weather = weather_str
            if self.cross_weather and self.rng.random() < 0.5:
                weather = "snow" if weather_str == "rain" else "rain"
            degraded, mask = synthesize(clean, weather, self.stats, self.rng)
            wid = _WEATHER[weather]
            map_weight = 1.0
        else:
            degraded = _load(os.path.join(self.dd, deg_fn))
            a, b = self.stats[weather_str]["a"][0], self.stats[weather_str]["b"][0]
            mask = np.clip(degraded.mean(2) - (a * clean.mean(2) + b), 0, 255)
            map_weight = self.real_map_weight

        clean, degraded, mask = self._crop(clean, degraded, mask[..., None])
        mask = mask[..., 0] if mask.ndim == 3 else mask
        clean, degraded, mask = self._flip([clean, degraded, mask])

        to_t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float() / 255.0
        return {
            "degraded": to_t(degraded).permute(2, 0, 1),
            "clean": to_t(clean).permute(2, 0, 1),
            "weather": int(wid),
            "deg_map": to_t(mask)[None, ...],
            "map_weight": float(map_weight),
        }
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/data/test_dataset.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat(data): paired dataset with real/synth mixing & flip augs"
```

---

## Phase 4 — 模型元件（shape-driven TDD）

> 所有模型測試於 CPU 執行，檢查前向 shape 與可微性。

### Task 9: 核心層（LayerNorm / MDTA / GDFN / TransformerBlock / 取樣）

**Files:**
- Create: `src/dlcv_hw4/models/layers.py`
- Test: `tests/models/test_layers.py`（先建 `tests/models/__init__.py`）

- [ ] **Step 1: 寫失敗測試**

`tests/models/test_layers.py`：
```python
import torch
from dlcv_hw4.models.layers import (
    LayerNorm, MDTA, GDFN, TransformerBlock, Downsample, Upsample)


def test_transformer_block_preserves_shape():
    x = torch.randn(2, 48, 16, 16)
    blk = TransformerBlock(dim=48, num_heads=2, ffn_expansion=2.66)
    y = blk(x)
    assert y.shape == x.shape


def test_mdta_and_gdfn_shapes():
    x = torch.randn(2, 32, 8, 8)
    assert MDTA(32, num_heads=4)(x).shape == x.shape
    assert GDFN(32, ffn_expansion=2.0)(x).shape == x.shape
    assert LayerNorm(32)(x).shape == x.shape


def test_down_up_sample():
    x = torch.randn(2, 48, 16, 16)
    d = Downsample(48)(x)
    assert d.shape == (2, 96, 8, 8)
    u = Upsample(96)(d)
    assert u.shape == (2, 48, 16, 16)
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/models/test_layers.py -v`
Expected: FAIL

- [ ] **Step 3: 實作**

`src/dlcv_hw4/models/layers.py`：
```python
"""PromptIR/Restormer 核心層：LayerNorm、MDTA、GDFN、TransformerBlock、上下採樣。"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class LayerNorm(nn.Module):
    """通道維 LayerNorm（with-bias），輸入 (B,C,H,W)。"""

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = x.var(1, keepdim=True, unbiased=False)
        x = (x - mu) / torch.sqrt(var + 1e-5)
        return x * self.weight[None, :, None, None] + self.bias[None, :, None, None]


class MDTA(nn.Module):
    """Multi-Dconv Head Transposed Attention（通道注意力，線性複雜度）。"""

    def __init__(self, dim, num_heads, bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        q = rearrange(q, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        k = rearrange(k, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        v = rearrange(v, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = rearrange(out, "b head c (h w) -> b (head c) h w", head=self.num_heads, h=h, w=w)
        return self.project_out(out)


class GDFN(nn.Module):
    """Gated-Dconv Feed-Forward Network。"""

    def __init__(self, dim, ffn_expansion, bias=False):
        super().__init__()
        hidden = int(dim * ffn_expansion)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion=2.66, bias=False):
        super().__init__()
        self.norm1 = LayerNorm(dim)
        self.attn = MDTA(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim)
        self.ffn = GDFN(dim, ffn_expansion, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(dim, dim // 2, 3, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(dim, dim * 2, 3, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/models/test_layers.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat(models): core layers (LayerNorm/MDTA/GDFN/TransformerBlock)"
```

---

### Task 10: 頻率感知 block（修改③）

**Files:**
- Create: `src/dlcv_hw4/models/frequency.py`
- Test: `tests/models/test_frequency.py`

- [ ] **Step 1: 寫失敗測試**

`tests/models/test_frequency.py`：
```python
import torch
from dlcv_hw4.models.frequency import FrequencyBlock


def test_frequency_block_shape_and_grad():
    x = torch.randn(2, 48, 16, 16, requires_grad=True)
    blk = FrequencyBlock(dim=48)
    y = blk(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/models/test_frequency.py -v`
Expected: FAIL

- [ ] **Step 3: 實作**

`src/dlcv_hw4/models/frequency.py`：
```python
"""頻率感知 block：rFFT → 複數 1x1 學習頻譜濾波 → irFFT，殘差加回。"""
import torch
import torch.nn as nn
from .layers import LayerNorm


class FrequencyBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = LayerNorm(dim)
        # 複數頻譜：實/虛部各一條 1x1（合併為 2*dim 通道處理）
        self.freq_conv = nn.Sequential(
            nn.Conv2d(dim * 2, dim * 2, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim * 2, 1, bias=False),
        )
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.norm(x)
        spec = torch.fft.rfft2(y, norm="ortho")  # 複數 (B,C,H,W//2+1)
        spec = torch.cat([spec.real, spec.imag], dim=1)
        spec = self.freq_conv(spec)
        real, imag = spec.chunk(2, dim=1)
        spec = torch.complex(real, imag)
        y = torch.fft.irfft2(spec, s=(h, w), norm="ortho")
        return x + self.proj(y)
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/models/test_frequency.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat(models): frequency-aware block (FFT branch)"
```

---

### Task 11: Prompt block（PGM/PIM）+ 分類頭

**Files:**
- Create: `src/dlcv_hw4/models/prompt.py`
- Test: `tests/models/test_prompt.py`

- [ ] **Step 1: 寫失敗測試**

`tests/models/test_prompt.py`：
```python
import torch
from dlcv_hw4.models.prompt import PromptBlock


def test_prompt_block_outputs_feature_and_weights():
    x = torch.randn(2, 96, 16, 16)
    pb = PromptBlock(dim=96, prompt_len=5, prompt_size=16, num_heads=4)
    out, weights = pb(x)
    assert out.shape == x.shape
    assert weights.shape == (2, 5)  # 供分類頭/分析


def test_prompt_block_handles_other_resolution():
    x = torch.randn(1, 96, 24, 24)  # 與 prompt_size 不同 → 內部上採樣
    pb = PromptBlock(dim=96, prompt_len=5, prompt_size=16, num_heads=4)
    out, _ = pb(x)
    assert out.shape == x.shape
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/models/test_prompt.py -v`
Expected: FAIL

- [ ] **Step 3: 實作**

`src/dlcv_hw4/models/prompt.py`：
```python
"""PromptIR 的 Prompt Block：PGM 生成 input-conditioned prompt、PIM 與特徵互動。

回傳 (調變後特徵, prompt-weights)；prompt-weights 供雨/雪輔助分類使用。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .layers import TransformerBlock


class PromptBlock(nn.Module):
    def __init__(self, dim, prompt_len=5, prompt_size=16, num_heads=4, ffn_expansion=2.66):
        super().__init__()
        self.prompt_param = nn.Parameter(torch.randn(1, prompt_len, dim, prompt_size, prompt_size))
        self.linear = nn.Linear(dim, prompt_len)
        self.conv = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        # PIM：concat(特徵, prompt) → 降維 → TransformerBlock
        self.reduce = nn.Conv2d(dim * 2, dim, 1, bias=False)
        self.interact = TransformerBlock(dim, num_heads, ffn_expansion)

    def forward(self, x):
        b, c, h, w = x.shape
        emb = x.mean(dim=(2, 3))                       # GAP → (B,C)
        weights = F.softmax(self.linear(emb), dim=1)   # (B, prompt_len)
        prompt = weights[..., None, None, None] * self.prompt_param  # (B,L,C,ps,ps)
        prompt = prompt.sum(dim=1)                      # (B,C,ps,ps)
        prompt = F.interpolate(prompt, size=(h, w), mode="bilinear", align_corners=False)
        prompt = self.conv(prompt)
        fused = self.reduce(torch.cat([x, prompt], dim=1))
        return self.interact(fused), weights
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/models/test_prompt.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat(models): prompt block (PGM/PIM) returning prompt weights"
```

---

### Task 12: 全域光度校正 head（修改④）

**Files:**
- Create: `src/dlcv_hw4/models/photometric.py`
- Test: `tests/models/test_photometric.py`

- [ ] **Step 1: 寫失敗測試**

`tests/models/test_photometric.py`：
```python
import torch
from dlcv_hw4.models.photometric import PhotometricHead


def test_photometric_corrects_and_reports_ab():
    head = PhotometricHead(in_ch=3)
    x = torch.rand(2, 3, 16, 16)
    corrected, ab = head(x)
    assert corrected.shape == x.shape
    assert ab.shape == (2, 3, 2)  # per-channel (a,b)
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/models/test_photometric.py -v`
Expected: FAIL

- [ ] **Step 3: 實作**

`src/dlcv_hw4/models/photometric.py`：
```python
"""全域光度校正 head：從全域特徵預測 per-channel (a,b)，反轉 degraded≈a*clean+b。

校正：clean_hat ≈ (degraded - b) / a。輸出 (corrected, ab(B,3,2))。
"""
import torch
import torch.nn as nn


class PhotometricHead(nn.Module):
    def __init__(self, in_ch=3, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden, in_ch * 2, 1),
        )

    def forward(self, x):
        params = self.net(x).view(x.size(0), x.size(1), 2)  # (B,3,2)
        a = torch.sigmoid(params[..., 0]) * 1.0 + 0.4        # a∈[0.4,1.4]
        b = torch.sigmoid(params[..., 1]) * 1.0               # b∈[0,1]（值域已 0-1）
        a = a[:, :, None, None]
        b = b[:, :, None, None]
        corrected = torch.clamp((x - b) / a, 0.0, 1.0)
        ab = torch.stack([a.squeeze(-1).squeeze(-1), b.squeeze(-1).squeeze(-1)], dim=-1)
        return corrected, ab
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/models/test_photometric.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat(models): global photometric correction head"
```

---

### Task 13: 退化圖預測頭 + soft 空間 gate

**Files:**
- Create: `src/dlcv_hw4/models/degmap.py`
- Test: `tests/models/test_degmap.py`

- [ ] **Step 1: 寫失敗測試**

`tests/models/test_degmap.py`：
```python
import torch
from dlcv_hw4.models.degmap import DegradationMapHead


def test_degmap_predicts_map_and_gates():
    head = DegradationMapHead(in_ch=48)
    feat = torch.randn(2, 48, 16, 16)
    deg_map, gated = head(feat)
    assert deg_map.shape == (2, 1, 16, 16)
    assert gated.shape == feat.shape
    assert deg_map.min() >= 0 and deg_map.max() <= 1  # sigmoid
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/models/test_degmap.py -v`
Expected: FAIL

- [ ] **Step 3: 實作**

`src/dlcv_hw4/models/degmap.py`：
```python
"""退化圖預測頭：從特徵預測退化位置圖（sigmoid），並用其作 soft 空間注意力 gate。"""
import torch
import torch.nn as nn


class DegradationMapHead(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.pred = nn.Sequential(
            nn.Conv2d(in_ch, in_ch // 2, 3, padding=1), nn.GELU(),
            nn.Conv2d(in_ch // 2, 1, 1),
        )

    def forward(self, feat):
        deg_map = torch.sigmoid(self.pred(feat))      # (B,1,H,W)
        gated = feat * (1.0 + deg_map)                 # soft gate：退化處放大還原力度
        return deg_map, gated
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/models/test_degmap.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat(models): degradation-map head with soft spatial gate"
```

---

### Task 14: PromptIR 主體組裝

**Files:**
- Create: `src/dlcv_hw4/models/promptir.py`
- Test: `tests/models/test_promptir.py`

- [ ] **Step 1: 寫失敗測試**

`tests/models/test_promptir.py`：
```python
import torch
from dlcv_hw4.models.promptir import PromptIR


def test_promptir_forward_outputs():
    model = PromptIR(dim=16, num_blocks=[1, 1, 1, 1], num_refinement=1,
                     heads=[1, 2, 4, 8], prompt_len=5)
    x = torch.rand(1, 3, 64, 64)
    out = model(x)
    assert out["out"].shape == (1, 3, 64, 64)
    assert out["cls_logits"].shape == (1, 2)
    assert out["deg_map"].shape == (1, 1, 64, 64)
    assert out["photo_ab"].shape == (1, 3, 2)
    assert out["out"].min() >= 0 and out["out"].max() <= 1


def test_promptir_backward():
    model = PromptIR(dim=16, num_blocks=[1, 1, 1, 1], num_refinement=1,
                     heads=[1, 2, 4, 8], prompt_len=5)
    out = model(torch.rand(1, 3, 64, 64))
    out["out"].sum().backward()  # 不應拋例外
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/models/test_promptir.py -v`
Expected: FAIL

- [ ] **Step 3: 實作**

`src/dlcv_hw4/models/promptir.py`：
```python
"""PromptIR 主體：4 層 UNet + prompt blocks + 頻率/光度/退化圖改良。"""
import torch
import torch.nn as nn
from .layers import TransformerBlock, Downsample, Upsample
from .frequency import FrequencyBlock
from .prompt import PromptBlock
from .photometric import PhotometricHead
from .degmap import DegradationMapHead


def _seq(dim, n, heads):
    return nn.Sequential(*[TransformerBlock(dim, heads) for _ in range(n)])


class PromptIR(nn.Module):
    def __init__(self, dim=48, num_blocks=(4, 6, 6, 8), num_refinement=4,
                 heads=(1, 2, 4, 8), prompt_len=5, use_freq=True,
                 use_photometric=True, use_degmap=True):
        super().__init__()
        self.use_freq = use_freq
        self.use_photometric = use_photometric
        self.use_degmap = use_degmap

        self.photo = PhotometricHead(3) if use_photometric else None
        self.patch_embed = nn.Conv2d(3, dim, 3, padding=1, bias=False)

        # Encoder
        self.enc1 = _seq(dim, num_blocks[0], heads[0])
        self.down1 = Downsample(dim)
        self.enc2 = _seq(dim * 2, num_blocks[1], heads[1])
        self.down2 = Downsample(dim * 2)
        self.enc3 = _seq(dim * 4, num_blocks[2], heads[2])
        self.down3 = Downsample(dim * 4)
        self.latent = _seq(dim * 8, num_blocks[3], heads[3])
        self.freq = FrequencyBlock(dim * 8) if use_freq else None

        # Decoder（含 prompt block，介於每兩層之間）
        self.prompt3 = PromptBlock(dim * 4, prompt_len, 16, heads[2])
        self.up3 = Upsample(dim * 8)
        self.reduce3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=False)
        self.dec3 = _seq(dim * 4, num_blocks[2], heads[2])

        self.prompt2 = PromptBlock(dim * 2, prompt_len, 32, heads[1])
        self.up2 = Upsample(dim * 4)
        self.reduce2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=False)
        self.dec2 = _seq(dim * 2, num_blocks[1], heads[1])

        self.prompt1 = PromptBlock(dim, prompt_len, 64, heads[0])
        self.up1 = Upsample(dim * 2)
        self.dec1 = _seq(dim * 2, num_blocks[0], heads[0])

        self.refine = _seq(dim * 2, num_refinement, heads[0])
        self.degmap = DegradationMapHead(dim * 2) if use_degmap else None
        self.output = nn.Conv2d(dim * 2, 3, 3, padding=1, bias=False)

        # prompt 雨/雪分類頭（吃三層 prompt-weights 串接）
        self.classifier = nn.Linear(prompt_len * 3, 2)

    def forward(self, x):
        inp = x
        photo_ab = torch.zeros(x.size(0), 3, 2, device=x.device)
        if self.photo is not None:
            x, photo_ab = self.photo(x)

        f1 = self.enc1(self.patch_embed(x))
        f2 = self.enc2(self.down1(f1))
        f3 = self.enc3(self.down2(f2))
        lat = self.latent(self.down3(f3))
        if self.freq is not None:
            lat = self.freq(lat)

        p3, w3 = self.prompt3(f3)
        d3 = self.reduce3(torch.cat([self.up3(lat), p3], 1))
        d3 = self.dec3(d3)

        p2, w2 = self.prompt2(f2)
        d2 = self.reduce2(torch.cat([self.up2(d3), p2], 1))
        d2 = self.dec2(d2)

        p1, w1 = self.prompt1(f1)
        d1 = torch.cat([self.up1(d2), p1], 1)
        d1 = self.dec1(d1)

        r = self.refine(d1)
        if self.degmap is not None:
            deg_map, r = self.degmap(r)
        else:
            deg_map = torch.zeros(x.size(0), 1, x.size(2), x.size(3), device=x.device)

        out = torch.clamp(self.output(r) + inp, 0.0, 1.0)  # 全域殘差
        cls_logits = self.classifier(torch.cat([w1, w2, w3], dim=1))
        return {"out": out, "cls_logits": cls_logits, "deg_map": deg_map, "photo_ab": photo_ab}
```
> 注意：prompt block 內部會把 prompt 上採樣到當層解析度，故 `prompt_size` 僅為初始尺寸，不限制輸入解析度。

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/models/test_promptir.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat(models): assemble PromptIR with freq/photometric/degmap mods"
```

---

## Phase 5 — 損失函數

### Task 15: 基礎損失（Charbonnier / FFT / Edge / MS-SSIM）

**Files:**
- Create: `src/dlcv_hw4/losses/losses.py`
- Test: `tests/losses/test_basic_losses.py`（先建 `tests/losses/__init__.py`）

- [ ] **Step 1: 寫失敗測試**

`tests/losses/test_basic_losses.py`：
```python
import torch
from dlcv_hw4.losses.losses import charbonnier, fft_loss, edge_loss, msssim_loss


def test_charbonnier_zero_for_identical():
    x = torch.rand(2, 3, 16, 16)
    assert charbonnier(x, x).item() < 1e-3


def test_losses_positive_for_different():
    a = torch.rand(2, 3, 16, 16)
    b = torch.rand(2, 3, 16, 16)
    assert fft_loss(a, b).item() > 0
    assert edge_loss(a, b).item() > 0
    assert 0 <= msssim_loss(a, b).item() <= 1
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/losses/test_basic_losses.py -v`
Expected: FAIL

- [ ] **Step 3: 實作**

`src/dlcv_hw4/losses/losses.py`：
```python
"""還原損失：Charbonnier、FFT、Edge(Sobel)、MS-SSIM 及組合。"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ms_ssim


def charbonnier(pred, gt, eps=1e-3):
    return torch.sqrt((pred - gt) ** 2 + eps ** 2).mean()


def fft_loss(pred, gt):
    pf = torch.fft.rfft2(pred, norm="ortho")
    gf = torch.fft.rfft2(gt, norm="ortho")
    return (pf.abs() - gf.abs()).abs().mean()


_SOBEL_X = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
_SOBEL_Y = _SOBEL_X.t()


def _sobel(x):
    c = x.size(1)
    kx = _SOBEL_X.to(x.device).view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    ky = _SOBEL_Y.to(x.device).view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    gx = F.conv2d(x, kx, padding=1, groups=c)
    gy = F.conv2d(x, ky, padding=1, groups=c)
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)


def edge_loss(pred, gt):
    return F.l1_loss(_sobel(pred), _sobel(gt))


def msssim_loss(pred, gt):
    # data_range=1.0；小圖需 win_size 不超過邊長
    win = min(11, pred.size(-1) - (1 - pred.size(-1) % 2))
    win = max(3, win if win % 2 == 1 else win - 1)
    return 1.0 - ms_ssim(pred, gt, data_range=1.0, win_size=win)
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/losses/test_basic_losses.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat(losses): charbonnier/fft/edge/msssim primitives"
```

---

### Task 16: CombinedLoss（含兩階段切換 + 輔助項）

**Files:**
- Modify: `src/dlcv_hw4/losses/losses.py`
- Test: `tests/losses/test_combined.py`

- [ ] **Step 1: 寫失敗測試**

`tests/losses/test_combined.py`：
```python
import torch
from dlcv_hw4.losses.losses import CombinedLoss


def _fake_batch(map_weight=1.0):
    return {
        "clean": torch.rand(2, 3, 16, 16),
        "weather": torch.tensor([0, 1]),
        "deg_map": torch.rand(2, 1, 16, 16),
        "map_weight": torch.tensor([map_weight, map_weight]),
    }


def _fake_output(batch):
    return {
        "out": batch["clean"] + 0.1 * torch.randn_like(batch["clean"]),
        "cls_logits": torch.randn(2, 2),
        "deg_map": torch.rand(2, 1, 16, 16),
        "photo_ab": torch.zeros(2, 3, 2),
    }


def test_stage1_uses_all_terms():
    crit = CombinedLoss(w_fft=0.02, w_edge=0.03, w_msssim=0.05, w_cls=0.05, w_degmap=0.05)
    batch = _fake_batch()
    total, terms = crit(_fake_output(batch), batch, stage=1)
    for k in ["charbonnier", "fft", "edge", "msssim", "cls", "degmap"]:
        assert k in terms
    assert total.item() > 0


def test_stage2_only_charbonnier():
    crit = CombinedLoss(w_fft=0.02, w_edge=0.03, w_msssim=0.05, w_cls=0.05, w_degmap=0.05)
    batch = _fake_batch()
    total, terms = crit(_fake_output(batch), batch, stage=2)
    assert terms["fft"] == 0.0
    assert terms["msssim"] == 0.0
    assert terms["cls"] == 0.0
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/losses/test_combined.py -v`
Expected: FAIL

- [ ] **Step 3: 實作**

於 `losses.py` 追加：
```python
class CombinedLoss(nn.Module):
    """Stage 1：全部損失；Stage 2：只留 Charbonnier（純像素衝 PSNR）。"""

    def __init__(self, w_fft=0.02, w_edge=0.03, w_msssim=0.05, w_cls=0.05, w_degmap=0.05):
        super().__init__()
        self.w = dict(fft=w_fft, edge=w_edge, msssim=w_msssim, cls=w_cls, degmap=w_degmap)
        self.ce = nn.CrossEntropyLoss()

    def forward(self, output, batch, stage):
        pred, gt = output["out"], batch["clean"]
        terms = {"charbonnier": charbonnier(pred, gt)}
        total = terms["charbonnier"]
        if stage == 1:
            terms["fft"] = fft_loss(pred, gt)
            terms["edge"] = edge_loss(pred, gt)
            terms["msssim"] = msssim_loss(pred, gt)
            terms["cls"] = self.ce(output["cls_logits"], batch["weather"])
            mw = batch["map_weight"].view(-1, 1, 1, 1)
            terms["degmap"] = (F.l1_loss(output["deg_map"], batch["deg_map"],
                                         reduction="none") * mw).mean()
            for k in ["fft", "edge", "msssim", "cls", "degmap"]:
                total = total + self.w[k] * terms[k]
        else:
            for k in ["fft", "edge", "msssim", "cls", "degmap"]:
                terms[k] = 0.0
        return total, {k: (v.item() if torch.is_tensor(v) else v) for k, v in terms.items()}
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/losses/test_combined.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat(losses): CombinedLoss with two-stage toggle"
```

---

## Phase 6 — Engine（config / 指標 / 訓練 / 推論 / 繳交）

### Task 17: Config 載入 + CLI 覆寫 + run dir

**Files:**
- Create: `src/dlcv_hw4/engine/config.py`、`configs/default.yaml`
- Test: `tests/engine/test_config.py`（先建 `tests/engine/__init__.py`）

- [ ] **Step 1: 寫失敗測試**

`tests/engine/test_config.py`：
```python
from dlcv_hw4.engine.config import load_config, apply_overrides, create_run_dir


def test_override_nested_key(tmp_path):
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text("train:\n  lr: 0.0002\n  batch: 8\n")
    cfg = load_config(str(cfg_file))
    cfg = apply_overrides(cfg, ["train.lr=0.001", "train.batch=4"])
    assert cfg["train"]["lr"] == 0.001
    assert cfg["train"]["batch"] == 4


def test_create_run_dir_writes_config(tmp_path):
    run = create_run_dir(str(tmp_path), {"a": 1})
    import os
    assert os.path.exists(os.path.join(run, "config.yaml"))
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/engine/test_config.py -v`
Expected: FAIL

- [ ] **Step 3: 實作**

`src/dlcv_hw4/engine/config.py`：
```python
"""YAML config 載入、CLI 點分覆寫、results/<timestamp> run dir。"""
import datetime
import os
import subprocess
import yaml


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def _coerce(v):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    return v


def apply_overrides(cfg, overrides):
    """overrides: ['a.b=1', ...]，就地修改巢狀 dict。"""
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _coerce(val)
    return cfg


def create_run_dir(root, cfg):
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run = os.path.join(root, ts)
    os.makedirs(run, exist_ok=True)
    try:
        cfg = dict(cfg)
        cfg["_git"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        pass
    with open(os.path.join(run, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)
    return run
```

- [ ] **Step 4: 建立 `configs/default.yaml`**

```yaml
data:
  root: data/train
  test_root: data/test/degraded
  stats: degradation_stats.json
  val_ratio: 0.05
  seed: 0
  p_synth: 0.5
  real_map_weight: 0.5
  cross_weather: true
model:
  dim: 48
  num_blocks: [4, 6, 6, 8]
  num_refinement: 4
  heads: [1, 2, 4, 8]
  prompt_len: 5
  use_freq: true
  use_photometric: true
  use_degmap: true
loss:
  w_fft: 0.02
  w_edge: 0.03
  w_msssim: 0.05
  w_cls: 0.05
  w_degmap: 0.05
train:
  results_root: results
  stages:                      # 漸進解析度 + 兩階段
    - {patch: 128, epochs: 120, loss_stage: 1, lr: 0.0002, batch: 8}
    - {patch: 192, epochs: 60,  loss_stage: 1, lr: 0.0001, batch: 4}
    - {patch: 256, epochs: 40,  loss_stage: 2, lr: 0.00005, batch: 2}
  warmup_iters: 500
  min_lr: 0.000001
  ema_decay: 0.999
  amp: true
  num_workers: 8
infer:
  tta: true
```

- [ ] **Step 5: 執行確認通過**

Run: `uv run pytest tests/engine/test_config.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add -A && git commit -m "feat(engine): config load/override + run dir; default.yaml"
```

---

### Task 18: PSNR 指標

**Files:**
- Create: `src/dlcv_hw4/engine/metrics.py`
- Test: `tests/engine/test_metrics.py`

- [ ] **Step 1: 寫失敗測試**

`tests/engine/test_metrics.py`：
```python
import torch
from dlcv_hw4.engine.metrics import psnr


def test_psnr_identical_is_high():
    x = torch.rand(2, 3, 16, 16)
    assert psnr(x, x) > 80


def test_psnr_known_value():
    gt = torch.zeros(1, 3, 8, 8)
    pred = torch.full((1, 3, 8, 8), 0.1)
    # MSE=0.01 → PSNR=20log10(1/0.1)=20
    assert abs(psnr(pred, gt) - 20.0) < 0.1
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/engine/test_metrics.py -v`
Expected: FAIL

- [ ] **Step 3: 實作**

`src/dlcv_hw4/engine/metrics.py`：
```python
"""PSNR（batch 平均，data_range=max_val）。"""
import torch


def psnr(pred, gt, max_val=1.0):
    mse = torch.mean((pred - gt) ** 2, dim=(1, 2, 3))
    mse = torch.clamp(mse, min=1e-10)
    return (20 * torch.log10(torch.tensor(max_val)) - 10 * torch.log10(mse)).mean().item()
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/engine/test_metrics.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat(engine): psnr metric"
```

---

### Task 19: 樣本清單建構 + 驗證迴圈

**Files:**
- Create: `src/dlcv_hw4/engine/validate.py`
- Test: `tests/engine/test_validate.py`

提供 `build_samples()`（用 §Task2 切分組出 train/val 的 `(weather, deg_fn, clean_fn, wid)` 清單）與 `evaluate(model, loader)`。

- [ ] **Step 1: 寫失敗測試**

`tests/engine/test_validate.py`：
```python
import torch
from dlcv_hw4.engine.validate import evaluate


class _IdModel(torch.nn.Module):
    def forward(self, x):
        return {"out": x, "cls_logits": torch.zeros(x.size(0), 2),
                "deg_map": torch.zeros(x.size(0), 1, x.size(2), x.size(3)),
                "photo_ab": torch.zeros(x.size(0), 3, 2)}


def test_evaluate_returns_psnr():
    # degraded==clean → identity 模型 PSNR 很高
    batch = {"degraded": torch.rand(2, 3, 16, 16)}
    batch["clean"] = batch["degraded"].clone()
    loader = [batch]
    score = evaluate(_IdModel(), loader, device="cpu")
    assert score > 80
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/engine/test_validate.py -v`
Expected: FAIL

- [ ] **Step 3: 實作**

`src/dlcv_hw4/engine/validate.py`：
```python
"""驗證迴圈與樣本清單建構。"""
import os
import torch
from .metrics import psnr
from ..data.split import group_by_scene, scene_level_split


def build_samples(clean_dir, val_ratio, seed):
    """回傳 (train_samples, val_samples)，元素 (weather, deg_fn, clean_fn, wid)。"""
    train, val = [], []
    for weather, cprefix, dprefix, wid in [("rain", "rain_clean", "rain", 0),
                                           ("snow", "snow_clean", "snow", 1)]:
        groups = group_by_scene(clean_dir, cprefix)
        tr, va = scene_level_split(groups, val_ratio, seed)
        for bucket, dst in [(tr, train), (va, val)]:
            for _, files in bucket:
                for cf in files:
                    idx = cf.replace(cprefix + "-", "").replace(".png", "")
                    dst.append((weather, f"{dprefix}-{idx}.png", cf, wid))
    return train, val


@torch.no_grad()
def evaluate(model, loader, device="cuda"):
    model.eval()
    scores, n = 0.0, 0
    for batch in loader:
        x = batch["degraded"].to(device)
        gt = batch["clean"].to(device)
        out = model(x)["out"]
        scores += psnr(out, gt) * x.size(0)
        n += x.size(0)
    return scores / max(n, 1)
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/engine/test_validate.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat(engine): sample building + validation loop"
```

---

### Task 20: TTA 推論 + ensemble

**Files:**
- Create: `src/dlcv_hw4/engine/inference.py`
- Test: `tests/engine/test_inference.py`

- [ ] **Step 1: 寫失敗測試**

`tests/engine/test_inference.py`：
```python
import torch
from dlcv_hw4.engine.inference import tta_forward, ensemble_forward


class _IdModel(torch.nn.Module):
    def forward(self, x):
        return {"out": x}


def test_tta_identity_preserved():
    x = torch.rand(1, 3, 16, 16)
    out = tta_forward(_IdModel(), x)
    assert out.shape == x.shape
    assert torch.allclose(out, x, atol=1e-5)  # identity 經翻轉平均仍還原


def test_ensemble_averages():
    x = torch.rand(1, 3, 16, 16)
    out = ensemble_forward([_IdModel(), _IdModel()], x, tta=False)
    assert torch.allclose(out, x, atol=1e-5)
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/engine/test_inference.py -v`
Expected: FAIL

- [ ] **Step 3: 實作**

`src/dlcv_hw4/engine/inference.py`：
```python
"""翻轉 TTA（4 view）與多模型 ensemble。"""
import torch


_FLIPS = [(), (-1,), (-2,), (-1, -2)]  # 原圖、水平、垂直、水平+垂直


@torch.no_grad()
def tta_forward(model, x):
    acc = torch.zeros_like(x)
    for dims in _FLIPS:
        xi = torch.flip(x, dims) if dims else x
        yi = model(xi)["out"]
        yi = torch.flip(yi, dims) if dims else yi
        acc += yi
    return acc / len(_FLIPS)


@torch.no_grad()
def ensemble_forward(models, x, tta=True):
    acc = torch.zeros_like(x)
    for m in models:
        acc += tta_forward(m, x) if tta else m(x)["out"]
    return acc / len(models)
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/engine/test_inference.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat(engine): flip TTA + ensemble"
```

---

### Task 21: pred.npz 輸出

**Files:**
- Create: `src/dlcv_hw4/scripts/predict_npz.py`
- Test: `tests/scripts/test_predict_npz.py`（先建 `tests/scripts/__init__.py`）

- [ ] **Step 1: 寫失敗測試**

`tests/scripts/test_predict_npz.py`：
```python
import numpy as np
import torch
from PIL import Image
from dlcv_hw4.scripts.predict_npz import restore_to_npz


class _IdModel(torch.nn.Module):
    def forward(self, x):
        return {"out": x}


def test_npz_format(tmp_path):
    test_dir = tmp_path / "test"
    test_dir.mkdir()
    for name in ["0.png", "1.png"]:
        Image.fromarray(np.random.randint(0, 255, (32, 32, 3), np.uint8)).save(test_dir / name)
    out = tmp_path / "pred.npz"
    restore_to_npz(_IdModel(), str(test_dir), str(out), device="cpu", tta=False)
    data = np.load(out)
    assert set(data.files) == {"0.png", "1.png"}
    assert data["0.png"].shape == (3, 32, 32)
    assert data["0.png"].dtype == np.uint8
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/scripts/test_predict_npz.py -v`
Expected: FAIL

- [ ] **Step 3: 實作**

`src/dlcv_hw4/scripts/predict_npz.py`：
```python
"""對 test 影像推論並輸出 pred.npz（key=檔名, value=(3,H,W) uint8）。"""
import argparse
import os
import numpy as np
import torch
from PIL import Image

from ..engine.inference import tta_forward
from ..models.promptir import PromptIR
from ..engine.config import load_config


@torch.no_grad()
def restore_to_npz(model, test_dir, out_path, device="cuda", tta=True):
    model.to(device).eval()
    result = {}
    for fn in sorted(os.listdir(test_dir)):
        if not fn.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        img = np.asarray(Image.open(os.path.join(test_dir, fn)).convert("RGB"))
        x = torch.from_numpy(img).float().permute(2, 0, 1)[None] / 255.0
        x = x.to(device)
        out = tta_forward(model, x) if tta else model(x)["out"]
        arr = (out[0].clamp(0, 1) * 255.0).round().byte().cpu().numpy()  # (3,H,W)
        result[fn] = arr
    np.savez(out_path, **result)
    print(f"wrote {out_path} ({len(result)} images)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test-dir", default="data/test/degraded")
    ap.add_argument("--out", default="pred.npz")
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    model = PromptIR(**cfg["model"])
    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(state["model"] if "model" in state else state)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    restore_to_npz(model, args.test_dir, args.out, device, tta=not args.no_tta)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/scripts/test_predict_npz.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat(scripts): predict_npz output in required format"
```

---

### Task 22: 訓練迴圈（warmup-cosine / AMP / EMA / 漸進 / 兩階段）

**Files:**
- Create: `src/dlcv_hw4/engine/train.py`、`src/dlcv_hw4/scripts/train.py`
- Test: `tests/engine/test_train.py`

> DDP 在多卡由 `torchrun` 啟動；此處核心邏輯寫成單卡可跑、可被 DDP 包裹。測試只跑「微型 overfit 煙霧測試」確認 loss 下降。

- [ ] **Step 1: 寫失敗測試（overfit 煙霧測試）**

`tests/engine/test_train.py`：
```python
import torch
from torch.utils.data import DataLoader, TensorDataset
from dlcv_hw4.engine.train import train_one_stage
from dlcv_hw4.losses.losses import CombinedLoss


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Conv2d(3, 3, 3, padding=1)

    def forward(self, x):
        return {"out": torch.clamp(self.net(x), 0, 1),
                "cls_logits": torch.zeros(x.size(0), 2),
                "deg_map": torch.zeros(x.size(0), 1, x.size(2), x.size(3)),
                "photo_ab": torch.zeros(x.size(0), 3, 2)}


def _loader():
    deg = torch.rand(4, 3, 16, 16)
    clean = deg.clone()
    items = [{"degraded": deg[i], "clean": clean[i], "weather": 0,
              "deg_map": torch.zeros(1, 16, 16), "map_weight": 1.0} for i in range(4)]

    def collate(b):
        return {"degraded": torch.stack([x["degraded"] for x in b]),
                "clean": torch.stack([x["clean"] for x in b]),
                "weather": torch.tensor([x["weather"] for x in b]),
                "deg_map": torch.stack([x["deg_map"] for x in b]),
                "map_weight": torch.tensor([x["map_weight"] for x in b])}
    return DataLoader(items, batch_size=4, collate_fn=collate)


def test_train_one_stage_reduces_loss():
    model = _TinyModel()
    crit = CombinedLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = train_one_stage(model, _loader(), crit, opt, device="cpu",
                             epochs=3, loss_stage=2, warmup_iters=2,
                             min_lr=1e-6, base_lr=1e-3, amp=False, return_losses=True)
    assert losses[-1] < losses[0]
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/engine/test_train.py -v`
Expected: FAIL

- [ ] **Step 3: 實作核心訓練函式**

`src/dlcv_hw4/engine/train.py`：
```python
"""訓練核心：單一 stage 迴圈，含 warmup→cosine、AMP、EMA。多卡由外層 torchrun 包裹。"""
import copy
import math
import torch


def _lr_at(it, total, warmup, base_lr, min_lr):
    if it < warmup:
        return base_lr * (it + 1) / warmup
    prog = (it - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * prog))


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(p, alpha=1 - self.decay)


def train_one_stage(model, loader, criterion, optimizer, device, epochs,
                    loss_stage, warmup_iters, min_lr, base_lr, amp=True,
                    ema=None, return_losses=False):
    model.to(device).train()
    scaler = torch.cuda.amp.GradScaler(enabled=amp and device != "cpu")
    total_iters = epochs * len(loader)
    it = 0
    epoch_losses = []
    for _ in range(epochs):
        running = 0.0
        for batch in loader:
            lr = _lr_at(it, total_iters, warmup_iters, base_lr, min_lr)
            for g in optimizer.param_groups:
                g["lr"] = lr
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device != "cpu" else "cpu",
                                enabled=amp and device != "cpu"):
                out = model(batch["degraded"])
                loss, _ = criterion(out, batch, stage=loss_stage)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)
            running += loss.item()
            it += 1
        epoch_losses.append(running / len(loader))
    return epoch_losses if return_losses else None
```

- [ ] **Step 4: 執行確認通過**

Run: `uv run pytest tests/engine/test_train.py -v`
Expected: PASS

- [ ] **Step 5: 寫訓練進入點腳本**

`src/dlcv_hw4/scripts/train.py`：
```python
"""訓練進入點：依 config 的 stages 跑漸進解析度 + 兩階段，產出寫入 results/<ts>/。

多卡：torchrun --nproc_per_node=2 -m dlcv_hw4.scripts.train --config configs/default.yaml
"""
import argparse
import json
import os
import torch
from torch.utils.data import DataLoader

from ..engine.config import load_config, apply_overrides, create_run_dir
from ..engine.train import train_one_stage, EMA
from ..engine.validate import build_samples, evaluate
from ..data.dataset import PairedRestorationDataset
from ..losses.losses import CombinedLoss
from ..models.promptir import PromptIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="覆寫，如 train.stages... 不支援，請改 yaml")
    args = ap.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clean_dir = os.path.join(cfg["data"]["root"], "clean")
    deg_dir = os.path.join(cfg["data"]["root"], "degraded")
    train_s, val_s = build_samples(clean_dir, cfg["data"]["val_ratio"], cfg["data"]["seed"])

    run_dir = create_run_dir(cfg["train"]["results_root"], cfg)
    model = PromptIR(**cfg["model"]).to(device)
    criterion = CombinedLoss(**cfg["loss"])
    ema = EMA(model, cfg["train"]["ema_decay"])
    best = -1.0
    history = {"stages": []}

    for si, stage in enumerate(cfg["train"]["stages"]):
        ds = PairedRestorationDataset(
            deg_dir, clean_dir, train_s, cfg["data"]["stats"],
            patch=stage["patch"], p_synth=cfg["data"]["p_synth"],
            real_map_weight=cfg["data"]["real_map_weight"],
            cross_weather=cfg["data"]["cross_weather"], train=True, seed=cfg["data"]["seed"])
        loader = DataLoader(ds, batch_size=stage["batch"], shuffle=True,
                            num_workers=cfg["train"]["num_workers"], drop_last=True)
        opt = torch.optim.AdamW(model.parameters(), lr=stage["lr"], betas=(0.9, 0.999))
        losses = train_one_stage(model, loader, criterion, opt, device,
                        epochs=stage["epochs"], loss_stage=stage["loss_stage"],
                        warmup_iters=cfg["train"]["warmup_iters"],
                        min_lr=cfg["train"]["min_lr"], base_lr=stage["lr"],
                        amp=cfg["train"]["amp"], ema=ema, return_losses=True)

        val_ds = PairedRestorationDataset(
            deg_dir, clean_dir, val_s, cfg["data"]["stats"],
            patch=256, p_synth=0.0, train=False, seed=0)
        val_loader = DataLoader(val_ds, batch_size=2, num_workers=2)
        score = evaluate(ema.shadow, val_loader, device)
        print(f"[stage {si}] val PSNR (EMA) = {score:.3f}")
        history["stages"].append({"stage": si, "epoch_losses": losses, "val_psnr": score})
        with open(os.path.join(run_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
        torch.save({"model": model.state_dict(), "ema": ema.shadow.state_dict(),
                    "psnr": score}, os.path.join(run_dir, f"stage{si}.ckpt"))
        if score > best:
            best = score
            torch.save({"model": ema.shadow.state_dict(), "psnr": score},
                       os.path.join(run_dir, "best.ckpt"))
    print(f"best val PSNR = {best:.3f}; artifacts in {run_dir}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Commit**

```bash
git add -A && git commit -m "feat(engine): training loop + train entrypoint (progressive/two-stage)"
```

---

### Task 23: 端到端微型整合冒煙（真資料少量）

**Files:**
- Test: `tests/test_integration.py`

確認資料→模型→loss→一次訓練步驟→預測 npz 全鏈路在真資料子集可跑。

- [ ] **Step 1: 寫整合測試（標記 slow，預設可選跑）**

`tests/test_integration.py`：
```python
import os
import json
import numpy as np
import pytest
import torch
from PIL import Image

DATA = "data/train"


@pytest.mark.skipif(not os.path.isdir(DATA), reason="需要真實資料")
def test_end_to_end_one_step(tmp_path):
    from dlcv_hw4.data.dataset import PairedRestorationDataset
    from dlcv_hw4.models.promptir import PromptIR
    from dlcv_hw4.losses.losses import CombinedLoss

    stats = {"rain": {"a": [0.84, 0.14], "b": [0.28, 0.13],
                      "streak": {"density": [0.03, 0.08], "length": [8, 20],
                                 "angle_deg": [0, 15], "n_dir": [1, 3], "intensity": [120, 200]}},
             "snow": {"a": [0.89, 0.07], "b": [0.1, 0.07],
                      "flake": {"density": [0.01, 0.03], "radius": [1, 2], "intensity": [200, 255]}}}
    sp = tmp_path / "s.json"; sp.write_text(json.dumps(stats))
    samples = [("rain", "rain-1.png", "rain_clean-1.png", 0)]
    ds = PairedRestorationDataset(f"{DATA}/degraded", f"{DATA}/clean", samples,
                                  str(sp), patch=64, p_synth=0.0, train=True)
    item = ds[0]
    model = PromptIR(dim=16, num_blocks=[1, 1, 1, 1], num_refinement=1, heads=[1, 2, 4, 8])
    crit = CombinedLoss()
    batch = {k: (v[None] if torch.is_tensor(v) else torch.tensor([v])) for k, v in item.items()}
    out = model(batch["degraded"])
    loss, terms = crit(out, batch, stage=1)
    loss.backward()
    assert loss.item() > 0 and out["out"].shape == batch["degraded"].shape
```

- [ ] **Step 2: 執行**

Run: `uv run pytest tests/test_integration.py -v`
Expected: PASS（若無資料則 SKIP）

- [ ] **Step 3: Commit**

```bash
git add -A && git commit -m "test: end-to-end integration on real data subset"
```

---

## Phase 7 — 文件與品質

### Task 24: README、lint、消融說明

**Files:**
- Modify: `README.md`
- Create: `docs/ablation.md`

- [ ] **Step 1: 撰寫 README（題目要求章節）**

`README.md` 須含：
```markdown
# DLCV HW4 — PromptIR Rain/Snow Restoration

## Introduction
單一 PromptIR-based 盲模型同時還原雨/雪退化影像，疊加頻率感知 block、全域光度校正、prompt 雨雪輔助監督、退化圖預測，配合校正式跨天氣物理增強。

## Environment Setup
```bash
uv sync
```

## Usage
```bash
# 1) 校正退化統計
uv run python -m dlcv_hw4.scripts.calibrate_degradation --limit 1600
# 2) 訓練（雙卡）
torchrun --nproc_per_node=2 -m dlcv_hw4.scripts.train --config configs/default.yaml
# 3) 產生繳交檔
uv run python -m dlcv_hw4.scripts.predict_npz --ckpt results/<ts>/best.ckpt --out pred.npz
```

## Performance Snapshot
| Model | Val PSNR |
|---|---|
| (填入最終結果) | |
```

- [ ] **Step 2: 加 lint 設定**

Run: `uv add --group dev flake8`
建立 `setup.cfg`：
```ini
[flake8]
max-line-length = 100
extend-ignore = E203, W503
exclude = .venv,results,data
```

- [ ] **Step 3: 跑 lint 並修正**

Run: `uv run flake8 src/ tests/`
Expected: 無錯誤（修正所有回報）。

- [ ] **Step 4: 撰寫消融說明**

`docs/ablation.md`：記錄 §11 消融序列，每列「設定 / 假設 / val PSNR」表格欄位（供實驗時填入）。對應 config flag：`model.use_freq`、`model.use_photometric`、`model.use_degmap`、`data.p_synth`、`loss.*` 可逐項開關。

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "docs: README, flake8 config, ablation tracking doc"
```

---

### Task 25: Report 視覺化（training curve / confusion matrix / 還原樣例 / 退化分析）

**Files:**
- Create: `src/dlcv_hw4/engine/visualize.py`
- Modify: `src/dlcv_hw4/engine/validate.py`（加 `collect_cls_predictions`）
- Create: `src/dlcv_hw4/scripts/visualize.py`
- Test: `tests/engine/test_visualize.py`

> matplotlib 已是專案依賴；headless 需 `matplotlib.use("Agg")`。confusion matrix 以 numpy 自算，免 sklearn。

- [ ] **Step 1: 寫失敗測試**

`tests/engine/test_visualize.py`：
```python
import json
import numpy as np
import torch
from dlcv_hw4.engine.visualize import (
    plot_training_curve, plot_confusion_matrix, save_restoration_grid)
from dlcv_hw4.engine.validate import collect_cls_predictions


def test_plot_training_curve(tmp_path):
    history = {"stages": [{"stage": 0, "epoch_losses": [1.0, 0.5, 0.3], "val_psnr": 28.1},
                          {"stage": 1, "epoch_losses": [0.3, 0.25], "val_psnr": 31.2}]}
    out = tmp_path / "curve.png"
    plot_training_curve(history, str(out))
    assert out.exists() and out.stat().st_size > 0


def test_plot_confusion_matrix(tmp_path):
    out = tmp_path / "cm.png"
    cm = plot_confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1], ["rain", "snow"], str(out))
    assert out.exists()
    assert cm.shape == (2, 2)
    assert cm[0, 0] == 1 and cm[1, 1] == 2


def test_save_restoration_grid(tmp_path):
    deg = torch.rand(3, 32, 32); res = torch.rand(3, 32, 32); cln = torch.rand(3, 32, 32)
    out = tmp_path / "grid.png"
    save_restoration_grid([(deg, res, cln)], str(out))
    assert out.exists()


class _ClsModel(torch.nn.Module):
    def forward(self, x):
        b = x.size(0)
        return {"out": x, "cls_logits": torch.tensor([[2.0, 0.0]] * b),
                "deg_map": torch.zeros(b, 1, x.size(2), x.size(3)),
                "photo_ab": torch.zeros(b, 3, 2)}


def test_collect_cls_predictions():
    batch = {"degraded": torch.rand(2, 3, 16, 16), "weather": torch.tensor([0, 1])}
    yt, yp = collect_cls_predictions(_ClsModel(), [batch], device="cpu")
    assert yt == [0, 1] and yp == [0, 0]  # 模型恆預測類 0
```

- [ ] **Step 2: 執行確認失敗**

Run: `uv run pytest tests/engine/test_visualize.py -v`
Expected: FAIL

- [ ] **Step 3: 實作視覺化模組**

`src/dlcv_hw4/engine/visualize.py`：
```python
"""Report 視覺化：training curve、confusion matrix、還原樣例。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_training_curve(history, out_path):
    """history: {'stages':[{'epoch_losses':[...], 'val_psnr':float}, ...]}。"""
    losses, boundaries, psnrs = [], [], []
    for st in history["stages"]:
        losses.extend(st["epoch_losses"])
        boundaries.append(len(losses))
        psnrs.append((len(losses) - 1, st["val_psnr"]))
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(range(len(losses)), losses, "b-", label="train loss")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("loss", color="b")
    for b in boundaries[:-1]:
        ax1.axvline(b - 0.5, color="gray", ls="--", alpha=0.5)  # stage 邊界
    ax2 = ax1.twinx()
    xs, ys = zip(*psnrs)
    ax2.plot(xs, ys, "r o-", label="val PSNR")
    ax2.set_ylabel("val PSNR (dB)", color="r")
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, labels, out_path):
    n = len(labels)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)
    return cm


def save_restoration_grid(triples, out_path):
    """triples: [(degraded, restored, clean), ...]，每個為 (3,H,W) tensor 0-1。"""
    rows = len(triples)
    fig, axes = plt.subplots(rows, 3, figsize=(9, 3 * rows))
    if rows == 1:
        axes = axes[None, :]
    titles = ["degraded", "restored", "clean"]
    for r, triple in enumerate(triples):
        for c, img in enumerate(triple):
            arr = img.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
            axes[r, c].imshow(arr); axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(titles[c])
    fig.tight_layout(); fig.savefig(out_path, dpi=120); plt.close(fig)
```

- [ ] **Step 4: 加 `collect_cls_predictions` 到 validate.py**

於 `src/dlcv_hw4/engine/validate.py` 追加：
```python
@torch.no_grad()
def collect_cls_predictions(model, loader, device="cuda"):
    """回傳 (y_true:list[int], y_pred:list[int])，供 confusion matrix。"""
    model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        logits = model(batch["degraded"].to(device))["cls_logits"]
        y_pred.extend(logits.argmax(1).cpu().tolist())
        y_true.extend(batch["weather"].tolist())
    return y_true, y_pred
```

- [ ] **Step 5: 執行確認通過**

Run: `uv run pytest tests/engine/test_visualize.py -v`
Expected: PASS

- [ ] **Step 6: 寫視覺化進入點腳本**

`src/dlcv_hw4/scripts/visualize.py`：
```python
"""讀取 run_dir 產出 report 圖：training curve、confusion matrix、還原樣例。"""
import argparse
import json
import os
import torch
from torch.utils.data import DataLoader

from ..engine.config import load_config
from ..engine.visualize import (
    plot_training_curve, plot_confusion_matrix, save_restoration_grid)
from ..engine.validate import build_samples, collect_cls_predictions
from ..data.dataset import PairedRestorationDataset
from ..models.promptir import PromptIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", default=None, help="預設用 run-dir/best.ckpt")
    ap.add_argument("--n-samples", type=int, default=4)
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) training curve
    with open(os.path.join(args.run_dir, "history.json")) as f:
        history = json.load(f)
    plot_training_curve(history, os.path.join(args.run_dir, "training_curve.png"))

    # 2) 載入模型
    ckpt = args.ckpt or os.path.join(args.run_dir, "best.ckpt")
    model = PromptIR(**cfg["model"])
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state["model"] if "model" in state else state)
    model.to(device)

    # 3) val loader
    clean_dir = os.path.join(cfg["data"]["root"], "clean")
    deg_dir = os.path.join(cfg["data"]["root"], "degraded")
    _, val_s = build_samples(clean_dir, cfg["data"]["val_ratio"], cfg["data"]["seed"])
    val_ds = PairedRestorationDataset(deg_dir, clean_dir, val_s, cfg["data"]["stats"],
                                      patch=256, p_synth=0.0, train=False, seed=0)
    val_loader = DataLoader(val_ds, batch_size=4, num_workers=2)

    # 4) confusion matrix（雨/雪分類頭）
    yt, yp = collect_cls_predictions(model, val_loader, device)
    cm = plot_confusion_matrix(yt, yp, ["rain", "snow"],
                               os.path.join(args.run_dir, "confusion_matrix.png"))
    print("confusion matrix:\n", cm)

    # 5) 還原樣例
    triples = []
    for batch in val_loader:
        out = model(batch["degraded"].to(device))["out"].cpu()
        for i in range(batch["degraded"].size(0)):
            triples.append((batch["degraded"][i], out[i], batch["clean"][i]))
            if len(triples) >= args.n_samples:
                break
        if len(triples) >= args.n_samples:
            break
    save_restoration_grid(triples, os.path.join(args.run_dir, "restoration_samples.png"))
    print(f"saved figures to {args.run_dir}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 7: Commit**

```bash
git add -A && git commit -m "feat(viz): training curve, confusion matrix, restoration grid"
```

---

## 自我審查（spec 對照）

**1. Spec 覆蓋：**
- ⑤ 跨天氣物理增強 → Task 4–8（合成）、Task 8（cross_weather 混合）✓
- ① 多損失 → Task 15–16 ✓
- ② 漸進解析度 + 兩階段 → Task 17（config stages）、Task 22（train）✓
- ③ 頻率 block → Task 10、14 ✓
- ④ 光度校正 + prompt 輔助監督 → Task 12（photometric）、Task 11+14（prompt weights）、Task 16（CE）✓
- 退化圖輔助頭 → Task 13、14、16 ✓
- 場景級切分 → Task 2、19 ✓
- TTA/ensemble → Task 20 ✓
- pred.npz 格式 → Task 21 ✓
- results/<ts> + config/CLI + history.json → Task 17、22 ✓
- 校正一致性驗證 → Task 7 Step 6 ✓
- Report 視覺化（training curve / confusion matrix / 還原樣例）→ Task 25 ✓
- 退化分析圖表（(a,b) 分布、殘差直方圖、合成 vs 真實）→ Task 7 校正腳本輸出統計，可於 report 以該數據作圖（Task 25 模式可擴充）。
- ④ soft 條件化消融 → 屬訓練後實驗，對應 config flag，記於 `docs/ablation.md`（Task 24），不另開 code 任務。

**2. Placeholder 掃描：** 無 TBD/TODO；所有 code step 皆含完整程式。Performance Snapshot 表格與 ablation 表為「執行時填入實驗數值」，非程式 placeholder。

**3. 型別/介面一致：** dataset item keys、model output keys（`out/cls_logits/deg_map/photo_ab`）、`CombinedLoss(output,batch,stage)`、`psnr`、`build_samples` 四元組、stats JSON schema 跨任務一致。`PromptBlock.forward` 回傳 `(feat, weights)`，主體串接 `w1,w2,w3` 進 classifier，與 Task 11/14/16 一致。

---

## 已知後續調整點（執行時迭代，非阻擋）

- 合成 streak/flake 密度需依 Task 7 Step 6 的真實 pos_frac 比對微調，使 `(mask>30)` 比例貼近 rain≈0.6 / snow≈0.13。
- DDP：`scripts/train.py` 目前單卡可跑；雙卡需在 `main()` 內加 `init_process_group` 與 `DistributedSampler`、`DistributedDataParallel` 包裹（執行階段補上，介面不變）。
- 各 stage batch/patch 視 12GB VRAM 實測微調；必要時開 gradient checkpointing。
```
