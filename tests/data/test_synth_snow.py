import numpy as np
from dlcv_hw4.data.synth import render_snow


def test_snow_is_sparse_bright():
    rng = np.random.default_rng(0)
    params = {"density": [0.005, 0.01], "radius": [1, 2], "intensity": [200, 255]}
    layer = render_snow(rng, h=64, w=64, params=params)
    assert layer.shape == (64, 64)
    # 稀疏：高亮像素佔比低
    assert (layer > 100).mean() < 0.2
    assert layer.max() > 150  # 有明亮雪點


def test_snow_bimodal_large_flakes_cover_more():
    """large_frac>0 的大雪花應比純小雪點覆蓋更多像素（雙峰半徑生效）。"""
    small = {"density": [0.01, 0.01], "radius": [1, 1], "intensity": [255, 255]}
    big = {"density": [0.01, 0.01], "radius": [1, 1], "intensity": [255, 255],
           "radius_large": [4, 5], "large_frac": 1.0}
    ls = render_snow(np.random.default_rng(1), 64, 64, small)
    lb = render_snow(np.random.default_rng(1), 64, 64, big)
    assert (lb > 100).mean() > (ls > 100).mean()
