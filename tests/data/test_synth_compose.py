import numpy as np
from dlcv_hw4.data.synth import synthesize

STATS = {
    "rain": {"photometric": {"a": 0.85, "b": 20.0},
             "streak": {"n_dir": [1, 2], "angle_deg": 15, "density": 0.6,
                        "len_min": 40, "len_max": 120, "width": 5.0,
                        "opacity": 0.7, "brightness": 240.0,
                        "len_jitter": 0.2, "bright_jitter": 0.1}},
    "snow": {"photometric": {"a": 1.0, "b": 0.0},
             "flake": {"density": [0.004, 0.008], "radius_small": [0.8, 2.0],
                       "radius_large": [3.0, 4.0], "large_frac": 0.08,
                       "opacity": 0.5, "brightness": 245.0, "softness": 0.5}},
}


def test_synthesize_rain_outputs_image_and_mask():
    rng = np.random.default_rng(0)
    clean = rng.uniform(0, 255, (96, 96, 3)).astype(np.float32)
    degraded, mask = synthesize(clean, "rain", STATS, rng)
    assert degraded.shape == (96, 96, 3) and mask.shape == (96, 96)
    assert degraded.min() >= 0 and degraded.max() <= 255
    assert mask.max() > 0


def test_synthesize_snow_is_semi_transparent():
    rng = np.random.default_rng(2)
    clean = np.full((48, 48, 3), 60.0, np.float32)
    degraded, mask = synthesize(clean, "snow", STATS, rng)
    lit = mask > 1.0
    assert lit.any()
    vals = degraded[lit]
    assert vals.min() > 60.0
    assert vals.max() < 245.0


def test_synthesize_rain_photometric_lifts_dark():
    rng = np.random.default_rng(5)
    clean = np.full((32, 32, 3), 0.0, np.float32)
    degraded, _ = synthesize(clean, "rain", STATS, rng)
    # 非雨條暗像素 = 光度底 0.85*0+20 = 20；用低百分位檢查，不受雨條覆蓋率影響
    assert 15 < np.percentile(degraded, 5) < 35
