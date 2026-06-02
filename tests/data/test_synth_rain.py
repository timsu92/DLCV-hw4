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


def test_add_streak_softness_widens_profile():
    sharp = np.zeros((64, 64), np.float32)
    soft = np.zeros((64, 64), np.float32)
    _add_streak(sharp, x0=32, y0=10, length=40, angle_deg=0, width=2.0, opacity=1.0, softness=0.0)
    _add_streak(soft, x0=32, y0=10, length=40, angle_deg=0, width=2.0, opacity=1.0, softness=3.0)
    # 同 width，softness 大 → 垂直剖面更寬（羽化）
    assert (soft[30, :] > 0.1).sum() > (sharp[30, :] > 0.1).sum()


def test_render_rain_reaches_top_and_bottom_edges():
    # 起點外擴：高密度下雨條應觸及上下邊緣（無固定無雨帶）
    p = dict(_RAIN_P, density=1.5, softness=1.0)
    _, alpha = render_rain(np.random.default_rng(0), 96, 96, p)
    assert alpha[0, :].max() > 0.0
    assert alpha[-1, :].max() > 0.0
