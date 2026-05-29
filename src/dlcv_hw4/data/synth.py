"""校正式退化合成：光度層 + 雨條/雪花加性層。輸入/輸出皆 0-255 float32 (H,W,3)。"""
import numpy as np


def sample_ab(rng, a_mean, a_std, b_mean, b_std):
    """從常態取樣 (a,b) 並截到合理範圍。"""
    a = float(np.clip(rng.normal(a_mean, a_std), 0.4, 1.2))
    b = float(np.clip(rng.normal(b_mean, b_std), 0.0, 200.0))
    return a, b


def apply_photometric(clean, a, b):
    return np.clip(a * clean.astype(np.float32) + b, 0.0, 255.0)
