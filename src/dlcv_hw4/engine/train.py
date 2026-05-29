"""訓練核心：單一 stage 迴圈，含 warmup→cosine、AMP、EMA、梯度累積。

多卡由進入點以 DDP 包裝後傳入；EMA 對未包裝的核心模型更新（ema_src）。
分散式時傳入 DistributedSampler，每 epoch set_epoch 以正確 shuffle。
"""
import copy
import math
import torch


def _lr_at(it, total, warmup, base_lr, min_lr):
    if warmup > 0 and it < warmup:
        return base_lr * (it + 1) / warmup
    prog = (it - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * prog))


class EMA:
    """指數移動平均權重；shadow 為一份獨立、不需梯度的模型副本。"""

    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)


def train_one_stage(model, loader, criterion, optimizer, device, epochs,
                    loss_stage, warmup_iters, min_lr, base_lr, amp=True,
                    ema=None, accum_steps=1, ema_src=None, sampler=None,
                    return_losses=False):
    model.train()
    try:
        model.to(device)
    except Exception:
        pass
    ema_src = ema_src if ema_src is not None else model
    use_amp = amp and str(device) != "cpu"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    total_iters = epochs * len(loader)
    it = 0
    epoch_losses = []
    for epoch in range(epochs):
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        running = 0.0
        step = -1
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader):
            lr = _lr_at(it, total_iters, warmup_iters, base_lr, min_lr)
            for g in optimizer.param_groups:
                g["lr"] = lr
            batch = {k: (v.to(device) if torch.is_tensor(v) else v)
                     for k, v in batch.items()}
            with torch.autocast(device_type="cuda" if str(device) != "cpu" else "cpu",
                                enabled=use_amp):
                out = model(batch["degraded"])
                loss, _ = criterion(out, batch, stage=loss_stage)
            scaler.scale(loss / accum_steps).backward()
            if (step + 1) % accum_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(ema_src)
            running += loss.item()
            it += 1
        # flush 殘餘累積梯度（當 len(loader) 非 accum_steps 整數倍時，避免丟梯度）
        if step >= 0 and (step + 1) % accum_steps != 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(ema_src)
        epoch_losses.append(running / len(loader))
    return epoch_losses if return_losses else None
