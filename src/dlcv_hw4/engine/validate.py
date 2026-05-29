"""驗證迴圈與樣本清單建構。"""
import torch
from .metrics import psnr
from ..data.split import group_by_scene, scene_level_split


def build_samples(clean_dir, val_ratio, seed):
    """回傳 (train_samples, val_samples)，元素 (weather, deg_fn, clean_fn, wid)。"""
    train, val = [], []
    for weather, cprefix, dprefix, wid in [("rain", "rain_clean", "rain", 0),
                                           ("snow", "snow_clean", "snow", 1)]:
        groups = group_by_scene(clean_dir, cprefix)
        tr, va = scene_level_split(groups, val_ratio, seed)
        for bucket, dst in [(tr, train), (va, val)]:
            for _, files in bucket:
                for cf in files:
                    idx = cf.replace(cprefix + "-", "").replace(".png", "")
                    dst.append((weather, f"{dprefix}-{idx}.png", cf, wid))
    return train, val


@torch.no_grad()
def evaluate(model, loader, device="cuda"):
    model.eval()
    scores, n = 0.0, 0
    for batch in loader:
        x = batch["degraded"].to(device)
        gt = batch["clean"].to(device)
        out = model(x)["out"]
        scores += psnr(out, gt) * x.size(0)
        n += x.size(0)
    return scores / max(n, 1)


@torch.no_grad()
def collect_cls_predictions(model, loader, device="cuda"):
    """回傳 (y_true:list[int], y_pred:list[int])，供 confusion matrix。"""
    model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        logits = model(batch["degraded"].to(device))["cls_logits"]
        y_pred.extend(logits.argmax(1).cpu().tolist())
        y_true.extend(batch["weather"].tolist())
    return y_true, y_pred
