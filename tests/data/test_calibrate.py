import numpy as np
from dlcv_hw4.data.calibrate import fit_affine, summarize_pairs


def test_fit_affine_recovers_known_params():
    rng = np.random.default_rng(0)
    clean = rng.uniform(0, 255, (64, 64, 3)).astype(np.float32)
    degraded = np.clip(0.8 * clean + 30.0, 0, 255)
    a, b = fit_affine(clean, degraded)
    assert abs(a - 0.8) < 0.02
    assert abs(b - 30.0) < 2.0


def test_summarize_collects_distribution():
    rng = np.random.default_rng(1)
    pairs = []
    for _ in range(5):
        clean = rng.uniform(0, 255, (32, 32, 3)).astype(np.float32)
        degraded = np.clip(0.85 * clean + 25.0, 0, 255)
        pairs.append((clean, degraded))
    stats = summarize_pairs(pairs)
    assert abs(stats["a"][0] - 0.85) < 0.03
    assert abs(stats["b"][0] - 25.0) < 3.0
    assert "additive_pos_frac" in stats
