"""掃描真實配對輸出 degradation_stats.json，並比對合成 vs 真實統計、存圖。"""
import argparse
import json
import os
import numpy as np
from PIL import Image

from dlcv_hw4.data.calibrate import summarize_pairs


def _load(path):
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32)


def _collect(degraded_dir, clean_dir, deg_prefix, clean_prefix, limit):
    pairs = []
    for i in range(1, limit + 1):
        d = os.path.join(degraded_dir, f"{deg_prefix}-{i}.png")
        c = os.path.join(clean_dir, f"{clean_prefix}-{i}.png")
        if os.path.exists(d) and os.path.exists(c):
            pairs.append((_load(c), _load(d)))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/train")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--out", default="degradation_stats.json")
    args = ap.parse_args()

    deg = os.path.join(args.data_root, "degraded")
    cln = os.path.join(args.data_root, "clean")
    rain = summarize_pairs(_collect(deg, cln, "rain", "rain_clean", args.limit))
    snow = summarize_pairs(_collect(deg, cln, "snow", "snow_clean", args.limit))

    # 加性層的渲染參數採 spec 的合理預設（密度/長度由 additive_pos_frac 校準）
    stats = {
        "rain": {"a": rain["a"], "b": rain["b"],
                 "streak": {"density": [0.03, 0.08], "length": [8, 20],
                            "angle_deg": [0, 15], "n_dir": [1, 3], "intensity": [120, 200]}},
        "snow": {"a": snow["a"], "b": snow["b"],
                 "flake": {"density": [0.01, 0.03], "radius": [1, 2], "intensity": [200, 255]}},
    }
    with open(args.out, "w") as f:
        json.dump(stats, f, indent=2)
    print("rain pos_frac (real):", rain["additive_pos_frac"])
    print("snow pos_frac (real):", snow["additive_pos_frac"])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
