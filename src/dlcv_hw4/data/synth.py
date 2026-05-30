"""校正式退化合成：光度層 + 雨條/雪花加性層。輸入/輸出皆 0-255 float32 (H,W,3)。"""
import numpy as np


def sample_ab(rng, a_mean, a_std, b_mean, b_std):
    """從常態取樣 (a,b) 並截到合理範圍。"""
    a = float(np.clip(rng.normal(a_mean, a_std), 0.4, 1.2))
    b = float(np.clip(rng.normal(b_mean, b_std), 0.0, 200.0))
    return a, b


def apply_photometric(clean, a, b):
    return np.clip(a * clean.astype(np.float32) + b, 0.0, 255.0)


def render_rain_layer(rng, h, w, density, length, angle_deg, intensity):
    """產生單一方向的雨條亮度層 (H,W) 0-255。用稀疏點 + 方向性運動模糊。"""
    n = max(1, int(density * h * w / max(length, 1)))
    seeds = np.zeros((h, w), np.float32)
    ys = rng.integers(0, h, size=n)
    xs = rng.integers(0, w, size=n)
    seeds[ys, xs] = rng.uniform(0.6, 1.0, size=n) * intensity
    # 沿角度方向做運動模糊（角度離垂直 angle_deg）
    theta = np.deg2rad(angle_deg)
    dx, dy = np.sin(theta), np.cos(theta)
    layer = np.zeros_like(seeds)
    for t in range(length):
        shift_y = int(round(dy * t))
        shift_x = int(round(dx * t))
        layer += np.roll(np.roll(seeds, shift_y, axis=0), shift_x, axis=1) * (1 - t / length)
    return np.clip(layer, 0, 255)


def render_rain(rng, h, w, params):
    """合成 1–3 方向雨條，回傳 (H,W) 亮度層。params: dict of ranges。"""
    n_dir = int(rng.integers(params["n_dir"][0], params["n_dir"][1] + 1))
    total = np.zeros((h, w), np.float32)
    for _ in range(n_dir):
        angle = float(rng.uniform(-params["angle_deg"][1], params["angle_deg"][1]))
        angle = float(np.clip(angle, -15, 15))  # 物理先驗：離垂直 <=15
        total = np.maximum(total, render_rain_layer(
            rng, h, w,
            density=rng.uniform(*params["density"]),
            length=int(rng.uniform(*params["length"])),
            angle_deg=angle,
            intensity=rng.uniform(*params["intensity"]),
        ))
    return total


def render_snow(rng, h, w, params):
    """稀疏白色雪點亮度層 (H,W) 0-255。雙峰半徑：多數小雪點 + 少數大雪花。"""
    layer = np.zeros((h, w), np.float32)
    n = int(rng.uniform(*params["density"]) * h * w)
    ys = rng.integers(0, h, size=n)
    xs = rng.integers(0, w, size=n)
    vals = rng.uniform(*params["intensity"], size=n)
    large_frac = params.get("large_frac", 0.0)
    r_large = params.get("radius_large", params["radius"])
    for y, x, v in zip(ys, xs, vals):
        if large_frac > 0 and rng.random() < large_frac:
            r = int(rng.integers(r_large[0], r_large[1] + 1))  # 大雪花
        else:
            r = int(rng.integers(params["radius"][0], params["radius"][1] + 1))
        y0, y1 = max(0, y - r), min(h, y + r + 1)
        x0, x1 = max(0, x - r), min(w, x + r + 1)
        layer[y0:y1, x0:x1] = np.maximum(layer[y0:y1, x0:x1], v)
    return np.clip(layer, 0, 255)


def synthesize(clean, weather, stats, rng):
    """回傳 (degraded(H,W,3) 0-255, mask(H,W) 0-255)。mask = 加性層亮度。"""
    s = stats[weather]
    a, b = sample_ab(rng, s["a"][0], s["a"][1], s["b"][0], s["b"][1])
    base = apply_photometric(clean, a, b)
    h, w = clean.shape[:2]
    if weather == "rain":
        layer = render_rain(rng, h, w, s["streak"])
    else:
        layer = render_snow(rng, h, w, s["flake"])
    degraded = np.clip(base + layer[..., None], 0.0, 255.0)
    return degraded, layer
