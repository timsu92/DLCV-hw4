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
