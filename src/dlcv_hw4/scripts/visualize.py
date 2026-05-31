"""讀取 run_dir 產出 report 圖：training curve、confusion matrix、還原樣例。"""
import argparse
import json
import os
import torch
from torch.utils.data import DataLoader

from ..engine.config import load_config
from ..engine.visualize import (
    plot_training_curve, plot_confusion_matrix, save_restoration_grid)
from ..engine.validate import build_samples, collect_cls_predictions
from ..data.dataset import PairedRestorationDataset
from ..models.promptir import PromptIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", default=None, help="預設用 run-dir/best.ckpt")
    ap.add_argument("--n-samples", type=int, default=4)
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(os.path.join(args.run_dir, "history.json")) as f:
        history = json.load(f)
    plot_training_curve(history, os.path.join(args.run_dir, "training_curve.png"))

    ckpt = args.ckpt or os.path.join(args.run_dir, "best.ckpt")
    model = PromptIR(**cfg["model"])
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state["model"] if "model" in state else state)
    model.to(device).eval()

    clean_dir = os.path.join(cfg["data"]["root"], "clean")
    deg_dir = os.path.join(cfg["data"]["root"], "degraded")
    _, val_s = build_samples(clean_dir, cfg["data"]["val_ratio"], cfg["data"]["seed"])
    val_ds = PairedRestorationDataset(deg_dir, clean_dir, val_s, cfg["data"]["stats"],
                                      patch=256, p_synth=0.0, train=False, seed=0)
    val_loader = DataLoader(val_ds, batch_size=2, num_workers=2)

    with torch.no_grad():
        yt, yp = collect_cls_predictions(model, val_loader, device)
        cm = plot_confusion_matrix(yt, yp, ["rain", "snow"],
                                   os.path.join(args.run_dir, "confusion_matrix.png"))
        print("confusion matrix:\n", cm)

        triples = []
        for batch in val_loader:
            out = model(batch["degraded"].to(device))["out"].cpu()
            for i in range(batch["degraded"].size(0)):
                triples.append((batch["degraded"][i], out[i], batch["clean"][i]))
                if len(triples) >= args.n_samples:
                    break
            if len(triples) >= args.n_samples:
                break
    save_restoration_grid(triples, os.path.join(args.run_dir, "restoration_samples.png"))
    print(f"saved figures to {args.run_dir}")


if __name__ == "__main__":
    main()
