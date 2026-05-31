"""在 val set 上比較三種推論模式的逐天氣 PSNR：
  none  : 單次前向，無 TTA
  flip4 : 舊的 4-view 翻轉平均（tta_forward）
  geo   : 新的天氣分流幾何 self-ensemble（雨 x4 / 雪 x8，self_ensemble_forward）

用法：
  python -m dlcv_hw4.scripts.bench_tta --config configs/retrain.yaml \
      --ckpt results/20260531-032704/best.ckpt
"""
import argparse
import os
import statistics
import torch
from torch.utils.data import DataLoader

from ..data.dataset import PairedRestorationDataset
from ..engine.config import load_config
from ..engine.inference import tta_forward, self_ensemble_forward
from ..engine.validate import build_samples
from ..models.promptir import PromptIR

_W_NAME = {0: "rain", 1: "snow"}


def _psnr(out, clean):
    mse = torch.mean((out - clean) ** 2).clamp_min(1e-10)
    return float(-10 * torch.log10(mse))


@torch.no_grad()
def bench(model, cfg, device):
    clean_dir = os.path.join(cfg["data"]["root"], "clean")
    deg_dir = os.path.join(cfg["data"]["root"], "degraded")
    _, val_s = build_samples(clean_dir, cfg["data"]["val_ratio"], cfg["data"]["seed"])
    val_s = sorted(val_s, key=lambda s: s[1])
    val_ds = PairedRestorationDataset(
        deg_dir, clean_dir, val_s, cfg["data"]["stats"],
        patch=256, p_synth=0.0, train=False, seed=0,
    )
    loader = DataLoader(val_ds, batch_size=1, num_workers=2)

    modes = {
        "none": lambda d: model(d)["out"],
        "flip4": lambda d: tta_forward(model, d),
        "geo": lambda d: self_ensemble_forward(model, d),
    }
    # psnrs[mode][weather_int] = [per-sample psnr]
    psnrs = {m: {0: [], 1: []} for m in modes}

    for i, batch in enumerate(loader):
        deg = batch["degraded"].to(device)
        clean = batch["clean"][0]
        w = int(batch["weather"][0])
        for m, fn in modes.items():
            out = fn(deg)[0].clamp(0, 1).cpu()
            psnrs[m][w].append(_psnr(out, clean))
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(val_ds)}", flush=True)
    return psnrs


def _med(xs):
    return statistics.median(xs) if xs else float("nan")


def _mean(xs):
    return statistics.fmean(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/retrain.yaml")
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    model = PromptIR(**cfg["model"])
    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(state["model"] if "model" in state else state)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    psnrs = bench(model, cfg, device)

    for agg_name, agg in (("mean", _mean), ("median", _med)):
        print(f"\n=== val {agg_name} PSNR (dB) ===")
        print(f"{'mode':<8}{'rain':>10}{'snow':>10}{'overall':>10}")
        base = None
        for m in ("none", "flip4", "geo"):
            rain, snow = agg(psnrs[m][0]), agg(psnrs[m][1])
            allp = agg(psnrs[m][0] + psnrs[m][1])
            if base is None:
                base = allp
            delta = f"  ({allp - base:+.3f})" if m != "none" else ""
            print(f"{m:<8}{rain:>10.3f}{snow:>10.3f}{allp:>10.3f}{delta}")


if __name__ == "__main__":
    main()
