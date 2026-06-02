"""B 階段調參引擎：在指定 clean 圖上合成，與真實 degraded 並排存 PNG。

用法：
  python -m dlcv_hw4.scripts.tune_synth --weather rain --idx 1 50 150 \
      --stats degradation_stats.json --out results/tune_rain.png
"""
import argparse
import json
import os

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..data.synth import synthesize

_CLEAN = "data/train/clean"
_DEG = "data/train/degraded"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weather", choices=["rain", "snow"], required=True)
    ap.add_argument("--idx", nargs="+", default=["1", "50", "150"])
    ap.add_argument("--stats", default="degradation_stats.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.stats) as f:
        stats = json.load(f)
    rng = np.random.default_rng(args.seed)
    out = args.out or f"results/tune_{args.weather}.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)

    n = len(args.idx)
    fig, ax = plt.subplots(n, 3, figsize=(13, 4.3 * n))
    if n == 1:
        ax = ax[None, :]
    cols = ["clean", f"REAL {args.weather}", "OUR synth"]
    for r, idx in enumerate(args.idx):
        cc = np.asarray(Image.open(f"{_CLEAN}/{args.weather}_clean-{idx}.png").convert("RGB"), np.float32)
        real = np.asarray(Image.open(f"{_DEG}/{args.weather}-{idx}.png").convert("RGB"))
        synth, _ = synthesize(cc, args.weather, stats, rng)
        for c, im in enumerate([cc / 255, real / 255, np.clip(synth, 0, 255) / 255]):
            ax[r, c].imshow(im)
            ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title(cols[c], fontsize=14)
    plt.tight_layout()
    plt.savefig(out, dpi=88, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
