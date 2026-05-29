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
