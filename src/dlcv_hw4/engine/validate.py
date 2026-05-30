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
def evaluate_detailed(model, loader, device="cuda"):
    """回傳診斷字典：逐天氣 PSNR、cls 準確率、光度頭 a/b 均值（逐天氣）。

    PSNR 逐樣本計算再按天氣分組平均（比 batch 平均更適合分組）。
    """
    model.eval()
    agg = {"all": [0.0, 0], "rain": [0.0, 0], "snow": [0.0, 0]}
    cls_ok, cls_n = 0, 0
    photo = {0: [], 1: []}
    for batch in loader:
        x = batch["degraded"].to(device)
        gt = batch["clean"].to(device)
        wids = batch["weather"]
        out = model(x)
        mse = torch.mean((out["out"] - gt) ** 2, dim=(1, 2, 3)).clamp_min(1e-10)
        psnr_i = (-10 * torch.log10(mse)).cpu()
        for i, w in enumerate(wids.tolist()):
            name = "rain" if w == 0 else "snow"
            for key in ("all", name):
                agg[key][0] += psnr_i[i].item()
                agg[key][1] += 1
        if "cls_logits" in out:
            pred_w = out["cls_logits"].argmax(1).cpu()
            cls_ok += (pred_w == wids).sum().item()
            cls_n += len(wids)
        ab = out["photo_ab"].cpu()  # (B,3,2)
        for i, w in enumerate(wids.tolist()):
            photo[w].append((ab[i, :, 0].mean().item(), ab[i, :, 1].mean().item()))
    res = {f"psnr_{k}" if k != "all" else "psnr": v[0] / max(v[1], 1)
           for k, v in agg.items()}
    res["cls_acc"] = cls_ok / max(cls_n, 1)
    for w, name in [(0, "rain"), (1, "snow")]:
        if photo[w]:
            arr = torch.tensor(photo[w])
            res[f"photo_a_{name}"] = arr[:, 0].mean().item()
            res[f"photo_b_{name}"] = arr[:, 1].mean().item()
    return res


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
