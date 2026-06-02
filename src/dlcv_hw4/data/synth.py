"""校正式退化合成：光度層 + 雨條/雪花加性層。輸入/輸出皆 0-255 float32 (H,W,3)。"""
import numpy as np


def apply_photometric(clean, a, b):
    return np.clip(a * clean.astype(np.float32) + b, 0.0, 255.0)


def _add_streak(alpha, x0, y0, length, angle_deg, width, opacity, softness=0.0):
    """在 alpha 場 (H,W) 上疊一條雨條：沿角度線段，垂直方向高斯柔邊，取 max 合成。

    angle_deg 為離垂直角度（0=正垂直）。softness 增大則邊緣羽化更柔（sigma 放大）。
    就地修改 alpha。
    """
    h, w = alpha.shape
    sigma = (width / 2.0) * (1.0 + softness)
    theta = np.deg2rad(angle_deg)
    dx, dy = np.sin(theta), np.cos(theta)          # 方向（離垂直）
    x1, y1 = x0 + dx * length, y0 + dy * length
    pad = int(sigma * 3 + 2)
    xlo = max(0, int(min(x0, x1)) - pad); xhi = min(w, int(max(x0, x1)) + pad)
    ylo = max(0, int(min(y0, y1)) - pad); yhi = min(h, int(max(y0, y1)) + pad)
    if xlo >= xhi or ylo >= yhi:
        return
    ys, xs = np.mgrid[ylo:yhi, xlo:xhi]
    vx, vy = x1 - x0, y1 - y0
    seg2 = vx * vx + vy * vy + 1e-6
    t = np.clip(((xs - x0) * vx + (ys - y0) * vy) / seg2, 0.0, 1.0)
    px, py = x0 + t * vx, y0 + t * vy
    dist2 = (xs - px) ** 2 + (ys - py) ** 2
    a = opacity * np.exp(-dist2 / (2.0 * sigma ** 2))
    sub = alpha[ylo:yhi, xlo:xhi]
    np.maximum(sub, a, out=sub)


def render_rain(rng, h, w, params):
    """R1 顯式平行雨條。回傳 (layer(H,W) 近白亮度, alpha(H,W) 0-1)。

    同圖共用固定 width（粗細一致）；多方向各畫 density 決定數量的長線段。
    """
    alpha = np.zeros((h, w), np.float32)
    n_dir = int(rng.integers(params["n_dir"][0], params["n_dir"][1] + 1))
    width = float(params["width"])                         # 同圖固定粗細
    lj = params.get("len_jitter", 0.0)
    bj = params.get("bright_jitter", 0.0)
    softness = params.get("softness", 0.0)
    n = max(1, int(params["density"] * h * w / max(params["len_max"], 1)))
    # 起點外擴到圖外：y 可在上方（雨條從頂部進入）、x 外擴少量水平漂移（角度 ≤15°），
    # 避免邊緣出現固定無雨帶。count 公式不變，圖內密度大致維持。
    lmax = max(params["len_max"], 1)
    x_margin = lmax * 0.3
    for _ in range(n_dir):
        angle = float(np.clip(rng.uniform(-params["angle_deg"], params["angle_deg"]), -15, 15))
        for _ in range(n):
            x0 = rng.uniform(-x_margin, w + x_margin)
            y0 = rng.uniform(-lmax, h)
            length = rng.uniform(params["len_min"], params["len_max"]) * (1.0 - lj * rng.random())
            opacity = params["opacity"] * (1.0 - bj * rng.random())
            _add_streak(alpha, x0, y0, length, angle, width, opacity, softness)
    layer = np.full((h, w), float(params["brightness"]), np.float32)
    return layer, alpha


def _add_flake(alpha, cy, cx, radius, opacity, softness, aspect=1.0):
    """在 alpha 場上疊一個高斯雪花，取 max 合成。就地修改 alpha。

    aspect>1 時垂直拉長為橢圓（雪花下飄方向），長軸=y、短軸=x，長寬比=aspect。
    """
    h, w = alpha.shape
    sigma = radius * (0.5 + softness)
    sy = sigma * aspect                                   # 垂直長軸
    sx = sigma                                            # 水平短軸
    pad = int(max(sy, sx) * 3 + 2)
    ylo = max(0, int(cy) - pad); yhi = min(h, int(cy) + pad)
    xlo = max(0, int(cx) - pad); xhi = min(w, int(cx) + pad)
    if ylo >= yhi or xlo >= xhi:
        return
    ys, xs = np.mgrid[ylo:yhi, xlo:xhi]
    dist2 = ((ys - cy) / sy) ** 2 + ((xs - cx) / sx) ** 2
    a = opacity * np.exp(-dist2 / 2.0)
    sub = alpha[ylo:yhi, xlo:xhi]
    np.maximum(sub, a, out=sub)


def render_snow(rng, h, w, params):
    """S1 抗鋸齒圓形雪花。回傳 (layer(H,W) 近白, alpha(H,W) 0-1)。"""
    alpha = np.zeros((h, w), np.float32)
    n = int(rng.uniform(*params["density"]) * h * w)
    large_frac = params.get("large_frac", 0.0)
    softness = params.get("softness", 0.5)
    aspect_max = params.get("aspect", 1.0)               # 1.0=全圓；>1 則部分垂直拉長橢圓
    for _ in range(n):
        cy = rng.uniform(0, h)
        cx = rng.uniform(0, w)
        if large_frac > 0 and rng.random() < large_frac:
            r = rng.uniform(*params["radius_large"])
        else:
            r = rng.uniform(*params["radius_small"])
        aspect = rng.uniform(1.0, aspect_max)            # 每片獨立：圓~橢圓自然混合
        _add_flake(alpha, cy, cx, r, params["opacity"], softness, aspect)
    layer = np.full((h, w), float(params["brightness"]), np.float32)
    return layer, alpha


def synthesize(clean, weather, stats, rng):
    """回傳 (degraded(H,W,3) 0-255, mask(H,W))。

    base = a*clean+b（光度層）；render 回傳 (layer 近白, alpha)；
    degraded = (1-alpha)*base + alpha*layer（alpha-over 半透明）；mask = degraded−base 的灰階加性殘差（與真實分支 dataset.py 一致）。
    """
    s = stats[weather]
    pm = s["photometric"]
    base = apply_photometric(clean, pm["a"], pm["b"])
    h, w = clean.shape[:2]
    if weather == "rain":
        layer, alpha = render_rain(rng, h, w, s["streak"])
    else:
        layer, alpha = render_snow(rng, h, w, s["flake"])
    a3 = alpha[..., None]
    lay3 = layer[..., None]
    degraded = np.clip((1.0 - a3) * base + a3 * lay3, 0.0, 255.0).astype(np.float32)
    mask = np.clip(degraded.mean(2) - base.mean(2), 0.0, 255.0).astype(np.float32)
    return degraded, mask
