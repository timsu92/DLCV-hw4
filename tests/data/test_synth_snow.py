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


def test_add_flake_aspect_makes_vertical_ellipse():
    alpha = np.zeros((61, 61), np.float32)
    _add_flake(alpha, cy=30, cx=30, radius=4.0, opacity=1.0, softness=0.5, aspect=2.0)
    # aspect=2 垂直拉長：通過中心的「列」延伸 > 「行」延伸
    v_extent = (alpha[:, 30] > 0.3).sum()
    h_extent = (alpha[30, :] > 0.3).sum()
    assert v_extent > h_extent + 2
