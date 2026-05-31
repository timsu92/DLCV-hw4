"""量測指定 dim 下，各 stage（patch + loss_stage）每卡可塞的最大 batch。

忠實複現訓練的記憶體路徑：AMP autocast forward → CombinedLoss → backward → AdamW step
（AdamW 兩組動量 buffer 在首次 step 後配置，故跑 ≥2 步才量得到穩態峰值）。

用法：
  python -m dlcv_hw4.scripts.probe_vram --dim 64
  python -m dlcv_hw4.scripts.probe_vram --dim 64 --ceil-mib 10240 --eff-batch 16
"""
import argparse
import torch

from ..models.promptir import PromptIR
from ..losses.losses import CombinedLoss

# 對齊 retrain.yaml 的三 stage：(name, patch, loss_stage)
_STAGES = [("stage0", 128, 1), ("stage1", 192, 1), ("stage2", 256, 2)]
_BATCH_SWEEP = [1, 2, 3, 4, 6, 8, 12, 16, 20, 24]


def _fake_batch(b, patch, device):
    return {
        "degraded": torch.rand(b, 3, patch, patch, device=device),
        "clean": torch.rand(b, 3, patch, patch, device=device),
        "weather": torch.randint(0, 2, (b,), device=device),
        "map_weight": torch.rand(b, device=device),
        "deg_map": torch.rand(b, 1, patch, patch, device=device),
        "photo_target": torch.rand(b, 2, device=device),
    }


def _peak_mib_for(model, crit, b, patch, loss_stage, device):
    """跑 2 步訓練，回傳峰值 MiB；OOM 回傳 None。"""
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        for _ in range(2):
            batch = _fake_batch(b, patch, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda"):
                out = model(batch["degraded"])
                loss, _ = crit(out, batch, stage=loss_stage)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9)
            scaler.step(opt)
            scaler.update()
        peak = torch.cuda.max_memory_allocated(device) / 1024**2
        return peak
    except torch.cuda.OutOfMemoryError:
        return None
    finally:
        del opt
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--ceil-mib", type=float, default=10240,
                    help="每卡記憶體上限（留 headroom 給 DDP bucket / cuFFT / 碎片）")
    ap.add_argument("--eff-batch", type=int, default=16, help="目標等效 batch")
    ap.add_argument("--gpus", type=int, default=2, help="DDP 卡數")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "需要 CUDA"
    device = torch.device("cuda:0")
    free0, total0 = torch.cuda.mem_get_info(device)
    print(f"GPU0: total {total0/1024**2:.0f} MiB, free {free0/1024**2:.0f} MiB")

    model = PromptIR(dim=args.dim).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"PromptIR(dim={args.dim}): {nparam/1e6:.2f}M params "
          f"(dim=48 約 35.6M → ×{nparam/1e6/35.6:.2f})\n")
    crit = CombinedLoss(w_photo=0.05, snow_weight=3.0).to(device)

    print(f"{'stage':<8}{'patch':>6}{'max_bs':>8}{'peak_MiB':>10}"
          f"{'→ batch×accum':>16}{'eff':>6}")
    plan = []
    for name, patch, ls in _STAGES:
        best_b, best_peak = 0, 0.0
        curve = []
        for b in _BATCH_SWEEP:
            peak = _peak_mib_for(model, crit, b, patch, ls, device)
            if peak is None:
                curve.append(f"bs{b}:OOM")
                break
            curve.append(f"bs{b}:{peak:.0f}")
            if peak <= args.ceil_mib:
                best_b, best_peak = b, peak
            if peak > args.ceil_mib:
                break  # 已超標，更大只會更糟
        print(f"  [{name}] " + "  ".join(curve), flush=True)
        # 等效 batch = bs × gpus × accum；取能整除 eff-batch 的最大可行 bs
        per_card_target = max(1, args.eff_batch // args.gpus)
        bs = min(best_b, per_card_target)
        while bs > 1 and per_card_target % bs != 0:
            bs -= 1
        accum = max(1, per_card_target // bs)
        eff = bs * args.gpus * accum
        plan.append((name, patch, bs, accum))
        print(f"{name:<8}{patch:>6}{best_b:>8}{best_peak:>10.0f}"
              f"{f'{bs}×{accum}':>16}{eff:>6}")

    print("\n建議 stages（貼進 config）：")
    for name, patch, bs, accum in plan:
        print(f"  - {{patch: {patch}, batch: {bs}, accum: {accum}}}  # {name}")


if __name__ == "__main__":
    main()
