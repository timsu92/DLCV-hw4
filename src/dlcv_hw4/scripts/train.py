"""訓練進入點：DataParallel 多卡 + 梯度累積 + 漸進解析度 + 兩階段，輸出 results/<ts>/。

單機多卡（自動偵測 GPU 數，使用 DataParallel）：
  uv run python -m dlcv_hw4.scripts.train --config configs/default.yaml
覆寫超參：--set train.stages 不支援巢狀清單覆寫，請直接改 yaml；純量可 --set data.p_synth=0.6
"""
import argparse
import json
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..engine.config import load_config, apply_overrides, create_run_dir
from ..engine.train import train_one_stage, EMA
from ..engine.validate import build_samples, evaluate
from ..data.dataset import PairedRestorationDataset
from ..losses.losses import CombinedLoss
from ..models.promptir import PromptIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_gpu = torch.cuda.device_count() if device == "cuda" else 0
    clean_dir = os.path.join(cfg["data"]["root"], "clean")
    deg_dir = os.path.join(cfg["data"]["root"], "degraded")
    train_s, val_s = build_samples(clean_dir, cfg["data"]["val_ratio"], cfg["data"]["seed"])

    run_dir = create_run_dir(cfg["train"]["results_root"], cfg)
    print(f"run dir: {run_dir} | device={device} n_gpu={n_gpu} "
          f"train={len(train_s)} val={len(val_s)}")
    core = PromptIR(**cfg["model"]).to(device)
    model = nn.DataParallel(core) if n_gpu > 1 else core
    criterion = CombinedLoss(**cfg["loss"]).to(device)
    ema = EMA(core, cfg["train"]["ema_decay"])
    best = -1.0
    history = {"stages": []}

    for si, stage in enumerate(cfg["train"]["stages"]):
        ds = PairedRestorationDataset(
            deg_dir, clean_dir, train_s, cfg["data"]["stats"],
            patch=stage["patch"], p_synth=cfg["data"]["p_synth"],
            real_map_weight=cfg["data"]["real_map_weight"],
            cross_weather=cfg["data"]["cross_weather"], train=True, seed=cfg["data"]["seed"])
        loader = DataLoader(ds, batch_size=stage["batch"], shuffle=True,
                            num_workers=cfg["train"]["num_workers"], drop_last=True,
                            pin_memory=(device == "cuda"))
        opt = torch.optim.AdamW(model.parameters(), lr=stage["lr"], betas=(0.9, 0.999))
        accum = stage.get("accum", cfg["train"].get("accum_steps", 1))
        losses = train_one_stage(
            model, loader, criterion, opt, device,
            epochs=stage["epochs"], loss_stage=stage["loss_stage"],
            warmup_iters=cfg["train"]["warmup_iters"], min_lr=cfg["train"]["min_lr"],
            base_lr=stage["lr"], amp=cfg["train"]["amp"], ema=ema,
            accum_steps=accum, ema_src=core, return_losses=True)

        val_ds = PairedRestorationDataset(
            deg_dir, clean_dir, val_s, cfg["data"]["stats"],
            patch=256, p_synth=0.0, train=False, seed=0)
        val_loader = DataLoader(val_ds, batch_size=max(1, stage["batch"]), num_workers=2)
        score = evaluate(ema.shadow, val_loader, device)
        print(f"[stage {si}] patch={stage['patch']} accum={accum} "
              f"val PSNR (EMA) = {score:.3f}")
        history["stages"].append({"stage": si, "epoch_losses": losses, "val_psnr": score})
        with open(os.path.join(run_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
        torch.save({"model": core.state_dict(), "ema": ema.shadow.state_dict(),
                    "psnr": score}, os.path.join(run_dir, f"stage{si}.ckpt"))
        if score > best:
            best = score
            torch.save({"model": ema.shadow.state_dict(), "psnr": score},
                       os.path.join(run_dir, "best.ckpt"))
    print(f"best val PSNR = {best:.3f}; artifacts in {run_dir}")


if __name__ == "__main__":
    main()
