import numpy as np
from dlcv_hw4.data.synth import apply_photometric


def test_apply_photometric_shifts_stats():
    clean = np.full((16, 16, 3), 100.0, np.float32)
    out = apply_photometric(clean, a=0.8, b=30.0)
    assert np.allclose(out, 0.8 * 100 + 30)


def test_apply_photometric_clamps():
    bright = apply_photometric(np.full((4, 4, 3), 250.0, np.float32), a=1.0, b=50.0)
    assert bright.max() <= 255.0
