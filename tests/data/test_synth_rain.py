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
