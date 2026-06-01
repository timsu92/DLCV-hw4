"""訓練進入點：DDP 多卡 + 梯度累積 + 漸進解析度 + 兩階段，輸出 results/<ts>/。

單機多卡（建議；torchrun 每卡一進程，NCCL all-reduce，近線性加速）：
  torchrun --nproc_per_node=2 -m dlcv_hw4.scripts.train --config configs/default.yaml
單卡（無 torchrun 時自動退化為單進程）：
  uv run python -m dlcv_hw4.scripts.train --config configs/default.yaml
純量覆寫：--set data.p_synth=0.6（巢狀 stages 清單請直接改 yaml）
"""
import argparse
import json
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ..engine.config import load_config, apply_overrides, create_run_dir
from ..engine.train import train_one_stage, EMA
from ..engine.validate import build_samples, evaluate_detailed
from ..data.dataset import PairedRestorationDataset
from ..losses.losses import CombinedLoss
from ..models.promptir import PromptIR


def _init_distributed():
    """回傳 (distributed, local_rank, rank, world_size)。"""
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return True, local_rank, dist.get_rank(), dist.get_world_size()
    return False, 0, 0, 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--resume", default=None,
                    help="stageN.ckpt：載入 core+EMA 權重續訓")
    ap.add_argument("--start-stage", type=int, default=0,
                    help="跳過此索引之前的 stage（配合 --resume）")
    ap.add_argument("--run-dir", default=None,
                    help="沿用既有 run dir（續寫 history.json，不另開時間戳目錄）")
    args = ap.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)

    distributed, local_rank, rank, world = _init_distributed()
    if torch.cuda.is_available():
        device = f"cuda:{local_rank}" if distributed else "cuda"
    else:
        device = "cpu"
    is_main = rank == 0

    clean_dir = os.path.join(cfg["data"]["root"], "clean")
    deg_dir = os.path.join(cfg["data"]["root"], "degraded")
    train_s, val_s = build_samples(clean_dir, cfg["data"]["val_ratio"], cfg["data"]["seed"])

    if is_main:
        run_dir = args.run_dir or create_run_dir(cfg["train"]["results_root"], cfg)
        print(f"run dir: {run_dir} | device={device} distributed={distributed} "
              f"world={world} train={len(train_s)} val={len(val_s)}", flush=True)
    else:
        run_dir = None

    core = PromptIR(**cfg["model"]).to(device)
    best = -1.0
    if args.resume:
        # 在 DDP 包裝前載入，確保各 rank 起點一致
        ck = torch.load(args.resume, map_location=device)
        core.load_state_dict(ck["model"])
        best = float(ck.get("psnr", -1.0))
        if is_main:
            print(f"resumed core from {args.resume} (psnr={best:.3f}), "
                  f"start_stage={args.start_stage}", flush=True)
    # find_unused_parameters：stage 2 純 Charbonnier 時 cls 輔助頭不進 loss，
    # 否則 DDP reducer 會卡在等不到的梯度而崩潰
    model = (DDP(core, device_ids=[local_rank], find_unused_parameters=True)
             if distributed else core)
    criterion = CombinedLoss(**cfg["loss"]).to(device)
    ema = EMA(core, cfg["train"]["ema_decay"]) if is_main else None
    if args.resume and is_main and "ema" in ck:
        ema.shadow.load_state_dict(ck["ema"])
    history = {"stages": []}
    if is_main and args.start_stage > 0:
        hp = os.path.join(run_dir, "history.json")
        if os.path.exists(hp):  # 續寫：保留已完成 stage 的 loss 曲線供報告使用
            with open(hp) as f:
                history = json.load(f)

    val_every = cfg["train"].get("val_every", 0)
    ckpt_every = cfg["train"].get("ckpt_every", 0)
    val_loader = None
    if is_main:
        val_ds = PairedRestorationDataset(
            deg_dir, clean_dir, val_s, cfg["data"]["stats"],
            patch=256, p_synth=0.0, train=False, seed=0)
        val_loader = DataLoader(val_ds, batch_size=2, num_workers=2)

    for si, stage in enumerate(cfg["train"]["stages"]):
        if si < args.start_stage:
            continue  # 已於先前 run 完成，由 --resume 載入其權重
        p_synth = stage.get("p_synth", cfg["data"]["p_synth"])  # per-stage 可覆寫
        ds = PairedRestorationDataset(
            deg_dir, clean_dir, train_s, cfg["data"]["stats"],
            patch=stage["patch"], p_synth=p_synth,
            real_map_weight=cfg["data"]["real_map_weight"],
            cross_weather=cfg["data"]["cross_weather"], train=True,
            seed=cfg["data"]["seed"] + rank)
        sampler = DistributedSampler(ds, shuffle=True) if distributed else None
        loader = DataLoader(ds, batch_size=stage["batch"], shuffle=(sampler is None),
                            sampler=sampler, num_workers=cfg["train"]["num_workers"],
                            drop_last=True, pin_memory=(device != "cpu"))
        opt = torch.optim.AdamW(model.parameters(), lr=stage["lr"], betas=(0.9, 0.999))
        accum = stage.get("accum", cfg["train"].get("accum_steps", 1))

        stage_rec = {"stage": si, "patch": stage["patch"], "epochs": stage["epochs"],
                     "p_synth": p_synth, "loss_stage": stage["loss_stage"],
                     "val_curve": []}
        history["stages"].append(stage_rec)  # 先掛上，val_hook 即時續寫

        def ckpt_hook(ep, _si=si):
            if is_main:
                torch.save({"model": ema.shadow.state_dict(), "psnr": best},
                           os.path.join(run_dir, f"stage{_si}_latest.ckpt"))
            if distributed:
                dist.barrier()

        def val_hook(ep, _si=si, _rec=stage_rec):
            nonlocal best
            if is_main:
                res = evaluate_detailed(ema.shadow, val_loader, device)
                res["epoch"] = ep
                _rec["val_curve"].append(res)
                print(f"[stage {_si} ep {ep}] PSNR all={res['psnr']:.3f} "
                      f"rain={res['psnr_rain']:.3f} snow={res['psnr_snow']:.3f} "
                      f"cls_acc={res['cls_acc']:.3f} "
                      f"photo_a(r/s)={res.get('photo_a_rain', 0):.2f}/"
                      f"{res.get('photo_a_snow', 0):.2f}", flush=True)
                with open(os.path.join(run_dir, "history.json"), "w") as f:
                    json.dump(history, f, indent=2)
                if res["psnr"] > best:
                    best = res["psnr"]
                    torch.save({"model": ema.shadow.state_dict(), "psnr": best},
                               os.path.join(run_dir, "best.ckpt"))
            if distributed:
                dist.barrier()  # 各 rank 同步等 rank0 驗證/存檔完

        losses = train_one_stage(
            model, loader, criterion, opt, device,
            epochs=stage["epochs"], loss_stage=stage["loss_stage"],
            warmup_iters=cfg["train"]["warmup_iters"], min_lr=cfg["train"]["min_lr"],
            base_lr=stage["lr"], amp=cfg["train"]["amp"], ema=ema,
            accum_steps=accum, ema_src=core, sampler=sampler, return_losses=True,
            val_every=val_every, val_hook=val_hook,
            ckpt_every=ckpt_every, ckpt_hook=ckpt_hook)

        if is_main:
            stage_rec["epoch_log"] = losses
            stage_rec["val_psnr"] = (stage_rec["val_curve"][-1]["psnr"]
                                     if stage_rec["val_curve"] else None)
            with open(os.path.join(run_dir, "history.json"), "w") as f:
                json.dump(history, f, indent=2)
            torch.save({"model": core.state_dict(), "ema": ema.shadow.state_dict(),
                        "psnr": stage_rec["val_psnr"]},
                       os.path.join(run_dir, f"stage{si}.ckpt"))
        if distributed:
            dist.barrier()  # 等 rank0 存檔完再進下一 stage

    if is_main:
        print(f"best val PSNR = {best:.3f}; artifacts in {run_dir}", flush=True)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
