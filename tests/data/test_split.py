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
