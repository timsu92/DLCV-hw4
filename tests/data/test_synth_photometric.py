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
