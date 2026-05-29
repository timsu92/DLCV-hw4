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


def test_val_patch_equals_image_size(tmp_path):
    # 驗證路徑：patch == 影像尺寸（32），train=False，real 分支含 mask。
    # 過去 _crop 會對 (H,W,1) mask 呼叫 PIL.fromarray 而崩潰。
    dd, cd, sp = _setup(tmp_path)
    samples = [("rain", f"rain-{i}.png", f"rain_clean-{i}.png", 0) for i in range(1, 4)]
    ds = PairedRestorationDataset(dd, cd, samples, sp, patch=32, p_synth=0.0, train=False)
    item = ds[0]
    assert item["degraded"].shape == (3, 32, 32)
    assert item["deg_map"].shape == (1, 32, 32)


def test_patch_larger_than_image_resizes(tmp_path):
    # patch > 影像 → 走 _resize 分支，需對 3-ch 與 1-ch mask 都安全
    dd, cd, sp = _setup(tmp_path)
    samples = [("rain", f"rain-{i}.png", f"rain_clean-{i}.png", 0) for i in range(1, 4)]
    ds = PairedRestorationDataset(dd, cd, samples, sp, patch=48, p_synth=0.0, train=False)
    item = ds[0]
    assert item["degraded"].shape == (3, 48, 48)
    assert item["deg_map"].shape == (1, 48, 48)
