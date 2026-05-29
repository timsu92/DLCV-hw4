import numpy as np
from dlcv_hw4.data.synth import synthesize

STATS = {
    "rain": {"a": [0.84, 0.14], "b": [73, 34],
             "streak": {"density": [0.03, 0.08], "length": [8, 20],
                        "angle_deg": [0, 15], "n_dir": [1, 3], "intensity": [120, 200]}},
    "snow": {"a": [0.89, 0.07], "b": [27, 18],
             "flake": {"density": [0.01, 0.03], "radius": [1, 2], "intensity": [200, 255]}},
}


def test_synthesize_rain_outputs_image_and_mask():
    rng = np.random.default_rng(0)
    clean = rng.uniform(0, 255, (64, 64, 3)).astype(np.float32)
    degraded, mask = synthesize(clean, weather="rain", stats=STATS, rng=rng)
    assert degraded.shape == (64, 64, 3)
    assert mask.shape == (64, 64)
    assert degraded.min() >= 0 and degraded.max() <= 255
    assert mask.max() > 0  # 有退化


def test_synthesize_snow_brighter_than_clean():
    rng = np.random.default_rng(2)
    clean = np.full((32, 32, 3), 100.0, np.float32)
    degraded, _ = synthesize(clean, weather="snow", stats=STATS, rng=rng)
    assert degraded.mean() > clean.mean()  # b>0 提亮
